"""Process-group initialisation and teardown."""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import timedelta

import torch
import torch.distributed as dist

from forgelm.parallel.mappings import ParallelGroups, build_parallel_groups
from forgelm.utils import get_logger

log = get_logger("forgelm.distributed")


@dataclass
class DistributedContext:
    """Everything a rank needs to know about its distributed environment."""

    rank: int
    world_size: int
    local_rank: int
    device: torch.device
    backend: str
    initialized: bool

    @property
    def device_type(self) -> str:
        return self.device.type

    @property
    def is_main(self) -> bool:
        return self.rank == 0

    @property
    def is_cuda(self) -> bool:
        return self.device.type == "cuda"


def init_distributed(
    *,
    tp_size: int = 1,
    pp_size: int = 1,
    device: str | None = None,
    timeout_minutes: int = 60,
) -> tuple[DistributedContext, ParallelGroups]:
    """Initialise ``torch.distributed`` from env vars and build parallel groups.

    Works with ``torchrun`` (``RANK``, ``WORLD_SIZE``, ``LOCAL_RANK``) as well as
    a single process with no launcher (trivial fallback, no process group).
    """

    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
        local_rank = local_rank % torch.cuda.device_count()
        torch.cuda.set_device(local_rank)
        dev = torch.device("cuda", local_rank)
        backend = "nccl"
    else:
        dev = torch.device(device)
        backend = "gloo"

    initialized = False
    if world_size > 1:
        if not dist.is_initialized():
            master_addr = os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
            master_port = os.environ.setdefault("MASTER_PORT", "29500")
            log.debug(
                "init_process_group backend=%s rank=%d world=%d %s:%s",
                backend,
                rank,
                world_size,
                master_addr,
                master_port,
            )
            dist.init_process_group(
                backend=backend,
                rank=rank,
                world_size=world_size,
                timeout=timedelta(minutes=timeout_minutes),
            )
        initialized = True

    groups = build_parallel_groups(world_size, rank, tp_size, pp_size, backend=backend)
    ctx = DistributedContext(
        rank=rank,
        world_size=world_size,
        local_rank=local_rank,
        device=dev,
        backend=backend,
        initialized=initialized,
    )
    return ctx, groups


def destroy_distributed() -> None:
    """Tear down the default process group if it exists."""

    if dist.is_available() and dist.is_initialized():
        try:
            dist.barrier()
        finally:
            dist.destroy_process_group()


def barrier_if_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
