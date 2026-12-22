"""Data-parallel wrappers: PyTorch DDP and FSDP2 (``fully_shard``).

* ``ddp``   - replicates the full model on every DP rank and all-reduces grads.
* ``fsdp2`` - shards parameters, gradients and optimizer state across the DP
  group (ZeRO-3 style), gathering parameters just-in-time for compute.
  FSDP2 is supported for ``tp_size == 1`` (pure DP or PP+FSDP).

Gradient clipping works for every backend: DTensor grads (FSDP2) are reduced
across the DP group, sharded TP grads across the TP group.
"""

from __future__ import annotations

from typing import Any, cast

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.fsdp import CPUOffloadPolicy, MixedPrecisionPolicy, OffloadPolicy, fully_shard
from torch.distributed.tensor import DTensor
from torch.nn.parallel import DistributedDataParallel

from forgelm.config import ModelConfig, ParallelConfig, Precision
from forgelm.models.transformer import GPTModel
from forgelm.parallel.mappings import ParallelGroups, global_rank


def _is_fsdp2_wrapped(model: nn.Module) -> bool:
    return hasattr(model, "set_requires_gradient_sync") and hasattr(model, "set_is_last_backward")


def build_dp_device_mesh(groups: ParallelGroups, device_type: str) -> DeviceMesh:
    """1-D device mesh over this rank's data-parallel group (as a sub-mesh of the world)."""

    if groups.pp_size == 1 and groups.tp_size == 1:
        return init_device_mesh(device_type, (groups.dp_size,), mesh_dim_names=("dp",))
    ranks = torch.empty(groups.pp_size, groups.tp_size, groups.dp_size, dtype=torch.int64)
    for d in range(groups.dp_size):
        for p in range(groups.pp_size):
            for t in range(groups.tp_size):
                ranks[p, t, d] = global_rank(d, p, t, groups.tp_size, groups.pp_size)
    mesh = DeviceMesh(device_type, ranks, mesh_dim_names=("pp", "tp", "dp"))
    return mesh["dp"]


def wrap_data_parallel(
    model: GPTModel,
    *,
    groups: ParallelGroups,
    parallel_config: ParallelConfig,
    model_config: ModelConfig,
    device: torch.device,
    precision: Precision,
) -> nn.Module:
    """Wrap the model for data parallelism according to ``parallel_config``."""

    if groups.dp_size <= 1:
        return model

    if groups.pp_size > 1:
        # Pipeline stages call embed/forward_layers directly, bypassing
        # ``DDP.forward`` (which prepares the reducer), so DDP cannot be used.
        # The trainer all-reduces gradients across the DP group manually after
        # every pipeline step and broadcasts weights at start-up. FSDP2 with
        # PP is rejected in config validation for the same reason.
        return model

    backend = parallel_config.data_parallel_backend
    if backend == "ddp":
        assert groups.dp_group is not None
        kwargs: dict[str, object] = {
            "process_group": groups.dp_group,
            "broadcast_buffers": False,
            "gradient_as_bucket_view": True,
            "find_unused_parameters": False,
        }
        if device.type == "cuda":
            kwargs["device_ids"] = [device.index]
        return DistributedDataParallel(model, **kwargs)  # type: ignore[arg-type]

    if backend == "fsdp2":
        if groups.tp_size > 1:
            raise NotImplementedError(
                "FSDP2 is supported with tensor_parallel_size == 1 only; use DDP for TP+DP "
                "or keep TP as the intra-node sharding dimension."
            )
        dp_mesh = build_dp_device_mesh(groups, device.type)
        mp_dtype: torch.dtype | None = None
        if parallel_config.fsdp_mixed_precision and device.type == "cuda":
            if precision == "bf16":
                mp_dtype = torch.bfloat16
            elif precision == "fp16":
                mp_dtype = torch.float16
        if mp_dtype is not None:
            mp_policy = MixedPrecisionPolicy(param_dtype=mp_dtype, reduce_dtype=torch.float32)
        else:
            mp_policy = MixedPrecisionPolicy()
        offload_policy: OffloadPolicy = (
            CPUOffloadPolicy() if parallel_config.fsdp_cpu_offload else OffloadPolicy()
        )
        # Shard each transformer block, then the root (embedding / LM head / final norm).
        for block in model.layers.values():
            fully_shard(block, mesh=dp_mesh, mp_policy=mp_policy, offload_policy=offload_policy)
        fully_shard(model, mesh=dp_mesh, mp_policy=mp_policy, offload_policy=offload_policy)
        return model

    raise ValueError(f"Unknown data_parallel_backend: {backend!r}")


def set_fsdp_grad_sync(model: nn.Module, *, sync: bool, is_last_backward: bool) -> None:
    """Toggle FSDP2 gradient reduction for gradient accumulation."""

    if _is_fsdp2_wrapped(model):
        model.set_requires_gradient_sync(sync, recurse=True)  # type: ignore[operator]
        model.set_is_last_backward(is_last_backward)  # type: ignore[operator]


def _grad_is_dtensor(grad: torch.Tensor | DTensor) -> bool:
    return isinstance(grad, DTensor)


def grad_norm_and_clip(
    model: nn.Module,
    max_norm: float,
    *,
    reduce_group: dist.ProcessGroup | None = None,
) -> float:
    """Compute the global gradient L2 norm and clip in place.

    Works for plain tensors, TP-sharded parameters (pass ``tp_group``) and
    FSDP2 DTensor grads (pass the DP group). Returns the pre-clip norm.
    """

    params = [p for p in model.parameters() if p.grad is not None]
    if not params:
        return 0.0
    first_grad = params[0].grad
    assert first_grad is not None
    first_local = cast(Any, first_grad).to_local() if _grad_is_dtensor(first_grad) else first_grad
    sq_sum = torch.zeros((), dtype=torch.float64, device=first_local.device)
    for p in params:
        grad = p.grad
        assert grad is not None
        local = cast(Any, grad).to_local() if _grad_is_dtensor(grad) else grad
        sq_sum += local.detach().to(torch.float64).pow(2).sum()

    if reduce_group is not None:
        sq_sum = sq_sum.clone()
        dist.all_reduce(sq_sum, op=dist.ReduceOp.SUM, group=reduce_group)

    total_norm = float(sq_sum.sqrt().item())
    if max_norm > 0 and total_norm > max_norm:
        clip_coef = max_norm / (total_norm + 1e-6)
        for p in params:
            grad = p.grad
            assert grad is not None
            if _grad_is_dtensor(grad):
                local_grad: torch.Tensor = cast(Any, grad).to_local()
                local_grad.mul_(clip_coef)
            else:
                grad.mul_(clip_coef)
    return total_norm
