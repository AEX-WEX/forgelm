"""Pipeline-parallel schedules: GPipe and 1F1B (non-interleaved).

Communication pattern (per microbatch, on every stage):

    forward:  prev_stage --activation--> this stage --activation--> next_stage
    backward: next_stage --grad--------> this stage --grad--------> prev_stage

Activations are sent as detached tensors; on non-first stages the received
tensor becomes a leaf with ``requires_grad=True`` so autograd accumulates the
gradient w.r.t. that leaf in ``x.grad``. After the local backward pass, that
gradient is sent to the previous stage.

``GPipeSchedule`` runs all forwards then all backwards (simple, high activation
memory). ``1F1B`` interleaves one forward with one backward in steady state so
in-flight activations are bounded by ``pipeline_parallel_size`` microbatches,
which is what makes large models fit.

This module intentionally uses explicit point-to-point sends/receives rather
than an autograd-aware P2P wrapper: the schedule owns the ordering, which makes
deadlocks easy to reason about and test on CPU/gloo as well as GPU/NCCL.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.distributed as dist

from forgelm.models.transformer import GPTModel
from forgelm.parallel.mappings import ParallelGroups

MicroBatch = tuple[torch.Tensor | None, torch.Tensor | None]


@dataclass
class _ForwardState:
    """Tensors kept alive between a microbatch's forward and backward pass."""

    loss: torch.Tensor | None = None
    hidden: torch.Tensor | None = None  # last local hidden state (non-last stages)
    input_leaf: torch.Tensor | None = None  # received activation (stages > 0)


class PipelineSchedule:
    """Base class shared by concrete schedules."""

    def __init__(
        self,
        model: GPTModel,
        groups: ParallelGroups,
        *,
        num_microbatches: int,
        activation_shape: tuple[int, int, int],
        comm_dtype: torch.dtype,
        device: torch.device,
        backward_scale: float = 1.0,
    ) -> None:
        if groups.pp_size <= 1:
            raise ValueError("PipelineSchedule requires pipeline_parallel_size > 1")
        if num_microbatches < 1:
            raise ValueError("num_microbatches must be >= 1")
        if backward_scale <= 0:
            raise ValueError("backward_scale must be positive")
        self.model = model
        self.groups = groups
        self.num_microbatches = num_microbatches
        self.activation_shape = activation_shape
        self.comm_dtype = comm_dtype
        self.device = device
        self.loss_scale = 1.0 / float(num_microbatches)
        # Static loss scaling for fp16 pipeline runs (the scaler multiplies the
        # loss before backward; gradients are unscaled by the trainer).
        self.backward_scale = float(backward_scale)
        self.is_first = model.is_first_stage
        self.is_last = model.is_last_stage
        self.prev_rank = groups.prev_pp_global_rank if not self.is_first else None
        self.next_rank = groups.next_pp_global_rank if not self.is_last else None
        if groups.pp_group is None:
            raise RuntimeError("pipeline schedule requires a non-trivial PP process group")
        self.pp_group = groups.pp_group
        # In-flight asynchronous sends: (work handle, tensor that must stay alive).
        # Blocking sends can deadlock in 1F1B (e.g. stage 0 sends activation mb1
        # while stage 1 sends gradient mb0). Async sends let both sides make progress.
        self._pending_sends: list[tuple[dist.Work | None, torch.Tensor]] = []
        self._max_pending_sends = 16

    # ------------------------------------------------------------------ P2P
    def _send(self, tensor: torch.Tensor, dst: int) -> None:
        payload = tensor.contiguous().clone() if tensor.is_contiguous() else tensor.contiguous()
        work = dist.isend(payload, dst=dst, group=self.pp_group)
        self._pending_sends.append((work, payload))
        if len(self._pending_sends) >= self._max_pending_sends:
            self._flush_sends()

    def _flush_sends(self) -> None:
        for work, _tensor in self._pending_sends:
            if work is not None:
                work.wait()
        self._pending_sends.clear()

    def _recv(self, dtype: torch.dtype | None = None) -> torch.Tensor:
        """Receive the activation produced by the previous pipeline stage."""

        assert self.prev_rank is not None
        tensor = torch.empty(self.activation_shape, dtype=dtype or self.comm_dtype, device=self.device)
        work = dist.irecv(tensor, src=self.prev_rank, group=self.pp_group)
        if work is not None:
            work.wait()
        return tensor

    def _recv_grad(self) -> torch.Tensor:
        """Receive the output gradient sent back by the next pipeline stage."""

        assert self.next_rank is not None
        tensor = torch.empty(self.activation_shape, dtype=self.comm_dtype, device=self.device)
        work = dist.irecv(tensor, src=self.next_rank, group=self.pp_group)
        if work is not None:
            work.wait()
        return tensor

    def _last_stage_global_rank(self) -> int:
        """Global rank of the last stage inside this rank's pipeline replica."""

        g = self.groups
        return g.global_rank - g.pp_rank * g.tp_size + (g.pp_size - 1) * g.tp_size

    def _broadcast_loss(self, value: float | None) -> float:
        """Share the last stage's scalar loss with every stage (for logging/metrics)."""

        tensor = torch.tensor(
            [float(value) if value is not None else 0.0], dtype=torch.float32, device=self.device
        )
        dist.broadcast(tensor, src=self._last_stage_global_rank(), group=self.pp_group)
        return float(tensor.item())

    # ------------------------------------------------------------------ forward / backward
    def _forward_microbatch(
        self,
        input_ids: torch.Tensor | None,
        labels: torch.Tensor | None,
        *,
        training: bool,
    ) -> _ForwardState:
        state = _ForwardState()
        if self.is_first:
            assert input_ids is not None, "first pipeline stage requires input_ids"
            hidden = self.model.embed(input_ids)
            if hidden.dtype != self.comm_dtype:
                hidden = hidden.to(self.comm_dtype)
            input_leaf = None
        else:
            input_leaf = self._recv()
            if training:
                input_leaf.requires_grad_(True)
            hidden = input_leaf

        hidden = self.model.forward_layers(hidden)

        if self.is_last:
            assert labels is not None, "last pipeline stage requires labels"
            logits = self.model.compute_logits(hidden)
            state.loss = self.model.compute_loss(logits, labels)
            state.input_leaf = input_leaf
        else:
            assert self.next_rank is not None
            self._send(hidden.detach().to(self.comm_dtype), self.next_rank)
            state.hidden = hidden
            state.input_leaf = input_leaf
        return state

    def _backward_microbatch(self, state: _ForwardState) -> None:
        if self.is_last:
            assert state.loss is not None
            (state.loss * (self.loss_scale * self.backward_scale)).backward()
            if not self.is_first:
                assert state.input_leaf is not None and self.prev_rank is not None
                assert state.input_leaf.grad is not None, "received activation did not get a gradient"
                self._send(state.input_leaf.grad.detach().to(self.comm_dtype), self.prev_rank)
        else:
            assert state.hidden is not None
            grad_hidden = self._recv_grad()
            torch.autograd.backward(state.hidden, grad_tensors=grad_hidden)
            if not self.is_first:
                assert state.input_leaf is not None and self.prev_rank is not None
                assert state.input_leaf.grad is not None, "received activation did not get a gradient"
                self._send(state.input_leaf.grad.detach().to(self.comm_dtype), self.prev_rank)
        state.hidden = None
        state.loss = None
        state.input_leaf = None

    # ------------------------------------------------------------------ public API
    def run_forward_only(self, micro_batches: Sequence[MicroBatch]) -> float:
        """Forward-only pass used for evaluation. Returns the mean loss on every stage."""

        losses: list[float] = []
        try:
            with torch.no_grad():
                for input_ids, labels in micro_batches:
                    state = self._forward_microbatch(input_ids, labels, training=False)
                    if self.is_last:
                        assert state.loss is not None
                        losses.append(float(state.loss.detach().item()))
        finally:
            self._flush_sends()
        mean_loss = sum(losses) / max(1, len(losses)) if self.is_last else None
        return self._broadcast_loss(mean_loss)

    def run_step(self, micro_batches: Sequence[MicroBatch]) -> float:
        raise NotImplementedError


class GPipeSchedule(PipelineSchedule):
    """All forwards, then all backwards. Simple baseline; memory grows with microbatches."""

    def run_step(self, micro_batches: Sequence[MicroBatch]) -> float:
        if len(micro_batches) != self.num_microbatches:
            raise ValueError(f"expected {self.num_microbatches} micro-batches, got {len(micro_batches)}")
        states: list[_ForwardState] = []
        losses: list[float] = []
        try:
            for input_ids, labels in micro_batches:
                state = self._forward_microbatch(input_ids, labels, training=True)
                if self.is_last:
                    assert state.loss is not None
                    losses.append(float(state.loss.detach().item()))
                states.append(state)
            for state in reversed(states):
                self._backward_microbatch(state)
        finally:
            self._flush_sends()
        mean_loss = sum(losses) / len(losses) if self.is_last else None
        return self._broadcast_loss(mean_loss)


class OneForwardOneBackwardSchedule(PipelineSchedule):
    """1F1B (non-interleaved) schedule: warmup forwards, steady 1F+1B, cooldown backwards."""

    def run_step(self, micro_batches: Sequence[MicroBatch]) -> float:
        if len(micro_batches) != self.num_microbatches:
            raise ValueError(f"expected {self.num_microbatches} micro-batches, got {len(micro_batches)}")
        num_microbatches = self.num_microbatches
        num_warmup = min(self.groups.pp_size - self.groups.pp_rank - 1, num_microbatches)
        num_remaining = num_microbatches - num_warmup
        states: dict[int, _ForwardState] = {}
        losses: list[float] = []

        def forward(mb: int) -> None:
            input_ids, labels = micro_batches[mb]
            state = self._forward_microbatch(input_ids, labels, training=True)
            if self.is_last:
                assert state.loss is not None
                losses.append(float(state.loss.detach().item()))
            states[mb] = state

        try:
            # 1. Warmup: fill the pipeline.
            for mb in range(num_warmup):
                forward(mb)

            # 2. Steady state: one forward and one backward per iteration.
            for i in range(num_remaining):
                forward(num_warmup + i)
                self._backward_microbatch(states.pop(i))

            # 3. Cooldown: drain remaining gradients.
            for mb in range(num_remaining, num_microbatches):
                self._backward_microbatch(states.pop(mb))
        finally:
            self._flush_sends()

        mean_loss = sum(losses) / len(losses) if self.is_last else None
        return self._broadcast_loss(mean_loss)


def build_pipeline_schedule(
    model: GPTModel,
    groups: ParallelGroups,
    *,
    num_microbatches: int,
    activation_shape: tuple[int, int, int],
    comm_dtype: torch.dtype,
    device: torch.device,
    schedule: str = "1f1b",
    backward_scale: float = 1.0,
) -> PipelineSchedule:
    """Factory for the configured pipeline schedule."""

    if schedule == "gpipe":
        return GPipeSchedule(
            model,
            groups,
            num_microbatches=num_microbatches,
            activation_shape=activation_shape,
            comm_dtype=comm_dtype,
            device=device,
            backward_scale=backward_scale,
        )
    if schedule == "1f1b":
        return OneForwardOneBackwardSchedule(
            model,
            groups,
            num_microbatches=num_microbatches,
            activation_shape=activation_shape,
            comm_dtype=comm_dtype,
            device=device,
            backward_scale=backward_scale,
        )
    raise ValueError(f"Unknown pipeline schedule: {schedule!r}")
