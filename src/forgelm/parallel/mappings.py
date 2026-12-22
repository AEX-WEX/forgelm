"""Rank <-> (data, pipeline, tensor) coordinate mapping.

Layout (TP fastest, then PP, then DP)::

    rank = dp_rank * (pp_size * tp_size) + pp_rank * tp_size + tp_rank

This matches the common Megatron-style convention where tensor-parallel ranks
are contiguous (NVLink/NVSwitch locality) and pipeline stages sit next to each
other within a data-parallel replica.

Groups are always created in a deterministic global order because
``torch.distributed.new_group`` is a collective: every rank must call it the
same number of times, in the same order.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import torch.distributed as dist


def rank_coords(rank: int, tp_size: int, pp_size: int) -> tuple[int, int, int]:
    """Return ``(pp_rank, tp_rank, dp_rank)`` for a global rank."""

    tp_rank = rank % tp_size
    pp_rank = (rank // tp_size) % pp_size
    dp_rank = rank // (tp_size * pp_size)
    return pp_rank, tp_rank, dp_rank


def global_rank(dp_rank: int, pp_rank: int, tp_rank: int, tp_size: int, pp_size: int) -> int:
    """Inverse of :func:`rank_coords`."""

    return dp_rank * (pp_size * tp_size) + pp_rank * tp_size + tp_rank


@dataclass(frozen=True)
class ParallelGroups:
    """Process groups and coordinates for the current rank."""

    tp_size: int = 1
    pp_size: int = 1
    dp_size: int = 1
    tp_rank: int = 0
    pp_rank: int = 0
    dp_rank: int = 0
    tp_group: dist.ProcessGroup | None = None
    pp_group: dist.ProcessGroup | None = None
    dp_group: dist.ProcessGroup | None = None
    global_rank: int = 0
    world_size: int = 1
    backend: str = "gloo"

    @classmethod
    def trivial(cls) -> ParallelGroups:
        """Single-process configuration (no process groups)."""

        return cls()

    @property
    def is_first_pp_stage(self) -> bool:
        return self.pp_rank == 0

    @property
    def is_last_pp_stage(self) -> bool:
        return self.pp_rank == self.pp_size - 1

    @property
    def prev_pp_global_rank(self) -> int:
        assert self.pp_rank > 0
        return self.global_rank - self.tp_size

    @property
    def next_pp_global_rank(self) -> int:
        assert self.pp_rank < self.pp_size - 1
        return self.global_rank + self.tp_size

    @property
    def is_tp_leader(self) -> bool:
        return self.tp_rank == 0


def build_parallel_groups(
    world_size: int,
    rank: int,
    tp_size: int,
    pp_size: int,
    *,
    backend: str = "gloo",
) -> ParallelGroups:
    """Create TP/PP/DP process groups for the current rank.

    Must be called by every rank in the default process group. Groups of size
    one are represented as ``None`` (communication is a no-op).
    """

    if tp_size < 1 or pp_size < 1:
        raise ValueError("tp_size and pp_size must be >= 1")
    if world_size % (tp_size * pp_size) != 0:
        raise ValueError(
            f"world_size ({world_size}) must be divisible by tp_size * pp_size ({tp_size} * {pp_size})"
        )
    dp_size = world_size // (tp_size * pp_size)
    if world_size == 1:
        if rank != 0:
            raise ValueError("rank must be 0 when world_size == 1")
        return ParallelGroups(backend=backend)

    distributed = dist.is_available() and dist.is_initialized()
    if not distributed:
        if world_size != 1:
            raise RuntimeError("build_parallel_groups requires an initialized process group")
        return ParallelGroups(backend=backend)

    def _group(ranks: list[int]) -> dist.ProcessGroup | None:
        if len(ranks) <= 1:
            return None
        return cast(dist.ProcessGroup, dist.new_group(ranks=ranks))

    # Order matters: every rank executes the same nested loop in the same order.
    tp_groups: dict[tuple[int, int], dist.ProcessGroup | None] = {}
    for d in range(dp_size):
        for p in range(pp_size):
            ranks = [global_rank(d, p, t, tp_size, pp_size) for t in range(tp_size)]
            tp_groups[(d, p)] = _group(ranks)

    pp_groups: dict[tuple[int, int], dist.ProcessGroup | None] = {}
    for d in range(dp_size):
        for t in range(tp_size):
            ranks = [global_rank(d, p, t, tp_size, pp_size) for p in range(pp_size)]
            pp_groups[(d, t)] = _group(ranks)

    dp_groups: dict[tuple[int, int], dist.ProcessGroup | None] = {}
    for p in range(pp_size):
        for t in range(tp_size):
            ranks = [global_rank(d, p, t, tp_size, pp_size) for d in range(dp_size)]
            dp_groups[(p, t)] = _group(ranks)

    pp_rank, tp_rank, dp_rank = rank_coords(rank, tp_size, pp_size)
    return ParallelGroups(
        tp_size=tp_size,
        pp_size=pp_size,
        dp_size=dp_size,
        tp_rank=tp_rank,
        pp_rank=pp_rank,
        dp_rank=dp_rank,
        tp_group=tp_groups[(dp_rank, pp_rank)],
        pp_group=pp_groups[(dp_rank, tp_rank)],
        dp_group=dp_groups[(pp_rank, tp_rank)],
        global_rank=rank,
        world_size=world_size,
        backend=backend,
    )
