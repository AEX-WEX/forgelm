"""Memory-mapped token datasets with deterministic, resumable batch sampling."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

_DTYPES = {"uint16": np.uint16, "uint32": np.uint32}


class PackedTokenDataset:
    """Fixed-length sequence chunks over a flat token stream.

    Chunk ``i`` is ``tokens[i * seq_len : i * seq_len + seq_len + 1]``; inputs
    are the first ``seq_len`` tokens and labels are shifted by one.
    """

    def __init__(self, bin_path: str | Path, seq_len: int, dtype: str = "uint16") -> None:
        if seq_len < 1:
            raise ValueError("seq_len must be >= 1")
        if dtype not in _DTYPES:
            raise ValueError(f"dtype must be one of {list(_DTYPES)}")
        path = Path(bin_path)
        if not path.is_file():
            raise FileNotFoundError(f"Token shard not found: {path}")
        self.path = path
        self.seq_len = int(seq_len)
        self.dtype = dtype
        self.tokens = np.memmap(path, dtype=_DTYPES[dtype], mode="r")
        self.num_tokens = int(self.tokens.shape[0])
        self.num_chunks = max(0, (self.num_tokens - 1) // self.seq_len)
        if self.num_chunks < 1:
            raise ValueError(f"{path} has {self.num_tokens} tokens, too few for seq_len={seq_len}")

    def __len__(self) -> int:
        return self.num_chunks

    def get_batch(self, indices: np.ndarray | list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather ``(input_ids, labels)`` for a list of chunk indices."""

        idx = np.asarray(indices, dtype=np.int64)
        if idx.ndim != 1:
            raise ValueError("indices must be 1-D")
        if idx.size and (idx.min() < 0 or idx.max() >= self.num_chunks):
            raise IndexError(f"chunk index out of range [0, {self.num_chunks})")
        seq = self.seq_len
        buffer = np.empty((idx.size, seq + 1), dtype=np.int64)
        for row, chunk in enumerate(idx):
            start = int(chunk) * seq
            buffer[row] = self.tokens[start : start + seq + 1]
        x = torch.from_numpy(buffer[:, :-1].copy())
        y = torch.from_numpy(buffer[:, 1:].copy())
        return x, y


def sample_batch_indices(
    dataset_len: int,
    *,
    global_batch_size: int,
    micro_batch_size: int,
    grad_accum_steps: int,
    step: int,
    seed: int,
    dp_rank: int = 0,
    dp_size: int = 1,
) -> np.ndarray:
    """Deterministically sample this DP rank's chunk indices for optimizer ``step``.

    Properties:
    * depends only on ``(seed, step)`` -> exact resume without storing sampler state;
    * each global batch is a uniform sample without replacement when the dataset
      is large enough, otherwise sampled with replacement;
    * different DP ranks receive disjoint rows, so no sample is duplicated within
      a step;
    * rows across pipeline stages of the same DP replica are identical.

    Returns an array of shape ``[grad_accum_steps, micro_batch_size]``.
    """

    expected = global_batch_size
    if expected != micro_batch_size * grad_accum_steps * dp_size:
        raise ValueError("global_batch_size must equal micro_batch_size * grad_accum_steps * dp_size")
    if not 0 <= dp_rank < dp_size:
        raise ValueError("dp_rank out of range")

    # SeedSequence gives well-mixed, independent streams for consecutive steps.
    rng = np.random.default_rng([seed, int(step), 0x5EED])
    if dataset_len >= expected:
        indices = rng.choice(dataset_len, size=expected, replace=False)
    else:
        indices = rng.integers(0, dataset_len, size=expected)
    indices = indices.reshape(dp_size, grad_accum_steps, micro_batch_size)
    return indices[dp_rank]


def eval_batch_indices(
    dataset_len: int,
    *,
    batch_size: int,
    batch_idx: int,
    dp_rank: int = 0,
    dp_size: int = 1,
) -> np.ndarray:
    """Deterministic sequential indices for evaluation (distinct across DP ranks)."""

    start = (batch_idx * dp_size + dp_rank) * batch_size
    indices = (start + np.arange(batch_size)) % dataset_len
    return indices
