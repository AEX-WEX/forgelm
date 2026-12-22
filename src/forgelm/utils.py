"""Small shared utilities: seeding, device helpers, logging setup."""

from __future__ import annotations

import logging
import os
import random
from typing import Any

import numpy as np
import torch


def set_seed(seed: int, *, deterministic: bool = False) -> None:
    """Seed Python, NumPy and PyTorch (CPU + all CUDA devices)."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def get_device(local_rank: int = 0) -> torch.device:
    """Pick CUDA when available, otherwise CPU."""

    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        return torch.device("cuda", local_rank)
    return torch.device("cpu")


def get_logger(name: str = "forgelm", level: int = logging.INFO) -> logging.Logger:
    """Idempotent logger factory."""

    logger = logging.getLogger(name)
    if not logger.handlers:
        logging.basicConfig(
            level=level,
            format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%H:%M:%S",
        )
        logger.setLevel(level)
    return logger


def rng_state() -> dict[str, Any]:
    """Capture RNG state for exact resume on a single process."""

    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def load_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        cuda_states = state["cuda"]
        if len(cuda_states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(cuda_states)


def human_int(n: float) -> str:
    """Format large numbers compactly (e.g. 12_300_000 -> '12.3M')."""

    for unit in ("", "K", "M", "B", "T"):
        if abs(n) < 1000:
            return f"{n:.1f}{unit}" if unit else f"{int(n)}"
        n /= 1000.0
    return f"{n:.1f}P"


def count_parameters(module: torch.nn.Module, *, trainable_only: bool = False) -> int:
    """Count unique parameters (tied/shared weights are counted once)."""

    seen: set[int] = set()
    total = 0
    for param in module.parameters():
        if id(param) in seen:
            continue
        seen.add(id(param))
        if trainable_only and not param.requires_grad:
            continue
        total += param.numel()
    return total
