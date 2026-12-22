"""Shared pytest fixtures and helpers for the ForgeLM test-suite."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

# Spawned distributed workers import their test module by name; make sure the
# tests directory is importable in child processes as well.
_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from forgelm.config import Config, DataConfig, ModelConfig, ParallelConfig, TrainConfig  # noqa: E402
from forgelm.data.tokenizer import ByteBPETokenizer, train_bpe  # noqa: E402


def make_model_config(**overrides: object) -> ModelConfig:
    params: dict[str, object] = {
        "vocab_size": 257,
        "d_model": 32,
        "n_layers": 2,
        "n_heads": 4,
        "n_kv_heads": 2,
        "d_ff": 64,
        "max_seq_len": 32,
        "dropout": 0.0,
        "tie_embeddings": True,
    }
    params.update(overrides)
    return ModelConfig(**params)  # type: ignore[arg-type]


@pytest.fixture
def model_config() -> ModelConfig:
    return make_model_config()


@pytest.fixture
def tiny_bins(tmp_path: Path) -> dict[str, object]:
    """Tiny random token shards + matching config for trainer tests."""

    rng = np.random.default_rng(0)
    train = rng.integers(0, 64, size=2048, dtype=np.uint16)
    val = rng.integers(0, 64, size=512, dtype=np.uint16)
    train_bin = tmp_path / "train.bin"
    val_bin = tmp_path / "val.bin"
    train.tofile(train_bin)
    val.tofile(val_bin)
    return {"train_bin": str(train_bin), "val_bin": str(val_bin)}


@pytest.fixture
def tiny_tokenizer(tmp_path: Path) -> tuple[ByteBPETokenizer, Path]:
    text = (
        "once upon a time there was a little girl who loved to play in the garden. "
        "the sun was warm and the flowers were bright. she smiled and ran to the tree. "
    ) * 12
    tokenizer = train_bpe(text, vocab_size=280)
    path = tmp_path / "tokenizer.json"
    tokenizer.save(path)
    return tokenizer, path


def make_train_config(
    *,
    train_bin: str,
    val_bin: str,
    output_dir: str,
    **train_overrides: object,
) -> Config:
    train_params: dict[str, object] = {
        "seed": 7,
        "max_steps": 4,
        "global_batch_size": 8,
        "micro_batch_size": 2,
        "seq_len": 16,
        "lr": 1e-3,
        "min_lr": 1e-4,
        "warmup_steps": 2,
        "weight_decay": 0.0,
        "grad_clip": 1.0,
        "precision": "fp32",
        "eval_interval": 2,
        "eval_iters": 1,
        "log_interval": 1,
        "save_interval": 2,
        "keep_last_k": 2,
        "output_dir": output_dir,
        "resume": False,
        "tensorboard": False,
    }
    train_params.update(train_overrides)
    return Config(
        model=ModelConfig(
            vocab_size=64,
            d_model=32,
            n_layers=2,
            n_heads=4,
            n_kv_heads=2,
            d_ff=64,
            max_seq_len=16,
            dropout=0.0,
            tie_embeddings=False,
        ),
        train=TrainConfig(**train_params),  # type: ignore[arg-type]
        parallel=ParallelConfig(),
        data=DataConfig(train_bin=train_bin, val_bin=val_bin, tokenizer_path=None, dtype="uint16"),
    )


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def assert_state_close(
    state_a: dict[str, torch.Tensor],
    state_b: dict[str, torch.Tensor],
    *,
    atol: float = 1e-6,
) -> None:
    assert set(state_a.keys()) == set(state_b.keys())
    for name in state_a:
        a = state_a[name].float()
        b = state_b[name].float()
        assert a.shape == b.shape, f"shape mismatch for {name}: {a.shape} vs {b.shape}"
        torch.testing.assert_close(a, b, atol=atol, rtol=1e-4, msg=lambda m, n=name: f"{n}: {m}")
