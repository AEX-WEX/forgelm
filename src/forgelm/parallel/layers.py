"""Megatron-style tensor-parallel layers.

Collective semantics (all become no-ops when ``tp_group is None``):

* ``copy_to_tp_region``    - identity forward, all-reduce backward.
  Used on the input of column-parallel layers: every rank computes a partial
  gradient for the (replicated) input, and those partials must be summed.
* ``reduce_from_tp_region`` - all-reduce forward, identity backward.
  Used on the output of row-parallel layers: outputs are partial sums and must
  be summed; the upstream gradient arrives identical on every rank.
* ``gather_from_tp_region`` - all-gather forward along the last dim, slice the
  local chunk backward. Used for the (padded) vocabulary logits.

Linear weights are stored *sharded* (``[out/tp, in]`` for column-parallel,
``[out, in/tp]`` for row-parallel), so each rank only materialises 1/tp of the
parameters and optimizer state. Inputs and outputs are replicated activations.
"""

from __future__ import annotations

import math

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F


def _all_reduce(tensor: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
    out = tensor.contiguous().clone()
    dist.all_reduce(out, op=dist.ReduceOp.SUM, group=group)
    return out


class _CopyToTPRegion(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, group: dist.ProcessGroup | None) -> torch.Tensor:
        ctx.group = group
        return x

    @staticmethod
    def backward(ctx, grad: torch.Tensor) -> tuple[torch.Tensor, None]:
        if ctx.group is not None:
            grad = _all_reduce(grad, ctx.group)
        return grad, None


class _ReduceFromTPRegion(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, group: dist.ProcessGroup | None) -> torch.Tensor:
        if group is None:
            return x
        return _all_reduce(x, group)

    @staticmethod
    def backward(ctx, grad: torch.Tensor) -> tuple[torch.Tensor, None]:
        return grad, None


class _GatherFromTPRegion(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, group: dist.ProcessGroup | None, dim: int) -> torch.Tensor:
        ctx.group = group
        ctx.dim = dim
        if group is None:
            return x
        world = dist.get_world_size(group)
        local = x.contiguous()
        gathered = [torch.empty_like(local) for _ in range(world)]
        dist.all_gather(gathered, local, group=group)
        ctx.rank = dist.get_rank(group)
        ctx.world = world
        return torch.cat(gathered, dim=dim)

    @staticmethod
    def backward(ctx, grad: torch.Tensor) -> tuple[torch.Tensor, None, None]:
        if ctx.group is None:
            return grad, None, None
        chunks = torch.chunk(grad, ctx.world, dim=ctx.dim)
        return chunks[ctx.rank].contiguous(), None, None


def copy_to_tp_region(x: torch.Tensor, group: dist.ProcessGroup | None) -> torch.Tensor:
    if group is None:
        return x
    return _CopyToTPRegion.apply(x, group)


def reduce_from_tp_region(x: torch.Tensor, group: dist.ProcessGroup | None) -> torch.Tensor:
    if group is None:
        return x
    return _ReduceFromTPRegion.apply(x, group)


def gather_from_tp_region(x: torch.Tensor, group: dist.ProcessGroup | None, dim: int = -1) -> torch.Tensor:
    if group is None:
        return x
    return _GatherFromTPRegion.apply(x, group, dim)


class ColumnParallelLinear(nn.Module):
    """``y = x W^T`` with ``W`` split along the output dimension (dim 0).

    With ``gather_output=True`` the sharded outputs are all-gathered along the
    last dimension; otherwise the output stays sharded (which is what the next
    row-parallel layer / attention heads expect).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        tp_group: dist.ProcessGroup | None = None,
        tp_size: int = 1,
        tp_rank: int = 0,
        bias: bool = False,
        gather_output: bool = False,
        init_std: float = 0.02,
    ) -> None:
        super().__init__()
        if out_features % tp_size != 0:
            raise ValueError(f"out_features ({out_features}) must be divisible by tp_size ({tp_size})")
        self.in_features = in_features
        self.out_features = out_features
        self.out_features_per_partition = out_features // tp_size
        self.tp_group = tp_group
        self.tp_size = tp_size
        self.tp_rank = tp_rank
        self.gather_output = gather_output
        self.init_std = init_std
        self.weight = nn.Parameter(torch.empty(self.out_features_per_partition, in_features))
        if bias:
            self.bias: nn.Parameter | None = nn.Parameter(torch.zeros(self.out_features_per_partition))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.weight, mean=0.0, std=self.init_std)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_parallel = copy_to_tp_region(x, self.tp_group)
        out = F.linear(x_parallel, self.weight, self.bias)
        if self.gather_output:
            out = gather_from_tp_region(out, self.tp_group, dim=-1)
        return out

    def extra_repr(self) -> str:
        return (
            f"in={self.in_features}, out={self.out_features}, "
            f"local_out={self.out_features_per_partition}, tp={self.tp_size}, gather={self.gather_output}"
        )


class RowParallelLinear(nn.Module):
    """``y = x W^T`` with ``W`` split along the input dimension (dim 1).

    The input is expected to be already sharded along its last dimension
    (``input_is_parallel=True``); outputs are all-reduced across TP ranks.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        tp_group: dist.ProcessGroup | None = None,
        tp_size: int = 1,
        tp_rank: int = 0,
        bias: bool = False,
        input_is_parallel: bool = True,
        init_std: float = 0.02,
    ) -> None:
        super().__init__()
        if in_features % tp_size != 0:
            raise ValueError(f"in_features ({in_features}) must be divisible by tp_size ({tp_size})")
        self.in_features = in_features
        self.out_features = out_features
        self.in_features_per_partition = in_features // tp_size
        self.tp_group = tp_group
        self.tp_size = tp_size
        self.tp_rank = tp_rank
        self.input_is_parallel = input_is_parallel
        self.init_std = init_std
        self.weight = nn.Parameter(torch.empty(out_features, self.in_features_per_partition))
        # Only rank 0 carries the bias so it is not multiplied by tp_size after all-reduce.
        if bias and tp_rank == 0:
            self.bias: nn.Parameter | None = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.weight, mean=0.0, std=self.init_std)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.input_is_parallel and self.tp_size > 1:
            x = x.chunk(self.tp_size, dim=-1)[self.tp_rank].contiguous()
        out = F.linear(x, self.weight, self.bias)
        return reduce_from_tp_region(out, self.tp_group)

    def extra_repr(self) -> str:
        return (
            f"in={self.in_features}, out={self.out_features}, "
            f"local_in={self.in_features_per_partition}, tp={self.tp_size}"
        )


class VocabParallelEmbedding(nn.Module):
    """Embedding table sharded across the vocabulary dimension.

    The vocabulary is padded up to a multiple of ``tp_size``; padded rows are
    never selected. Each rank looks up tokens in its own slice and the partial
    embeddings are summed across TP ranks (all ranks end up with the full
    hidden states).
    """

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        *,
        tp_group: dist.ProcessGroup | None = None,
        tp_size: int = 1,
        tp_rank: int = 0,
        init_std: float = 0.02,
    ) -> None:
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.tp_group = tp_group
        self.tp_size = tp_size
        self.tp_rank = tp_rank
        self.init_std = init_std
        self.padded_vocab_size = math.ceil(num_embeddings / tp_size) * tp_size
        self.num_embeddings_per_partition = self.padded_vocab_size // tp_size
        self.vocab_start_index = tp_rank * self.num_embeddings_per_partition
        self.vocab_end_index = self.vocab_start_index + self.num_embeddings_per_partition
        self.weight = nn.Parameter(torch.empty(self.num_embeddings_per_partition, embedding_dim))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.weight, mean=0.0, std=self.init_std)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self.tp_size == 1:
            return F.embedding(input_ids, self.weight)
        assert self.tp_group is not None
        # Tokens outside this rank's slice are masked out and mapped to a safe index.
        mask = (input_ids >= self.vocab_start_index) & (input_ids < self.vocab_end_index)
        local_ids = input_ids - self.vocab_start_index
        local_ids = torch.where(mask, local_ids, torch.zeros_like(local_ids))
        local_ids = local_ids.clamp(max=self.num_embeddings_per_partition - 1)
        out = F.embedding(local_ids, self.weight)
        out = out * mask.unsqueeze(-1).to(out.dtype)
        return reduce_from_tp_region(out, self.tp_group)
