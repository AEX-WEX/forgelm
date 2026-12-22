from __future__ import annotations

from itertools import pairwise
from pathlib import Path

import pytest
from pydantic import ValidationError

from forgelm.config import (
    Config,
    ModelConfig,
    TrainConfig,
    cosine_lr,
    load_config,
    microbatch_plan,
    resolve_precision,
)
from forgelm.train import apply_overrides, load_config_with_overrides


def base_config_dict() -> dict[str, object]:
    return {
        "model": {
            "vocab_size": 1024,
            "d_model": 128,
            "n_layers": 4,
            "n_heads": 4,
            "n_kv_heads": 2,
        },
        "train": {"max_steps": 10, "global_batch_size": 8, "micro_batch_size": 4},
        "parallel": {},
        "data": {"train_bin": "a.bin", "val_bin": "b.bin"},
    }


def test_model_config_defaults_and_derived_fields() -> None:
    m = ModelConfig(vocab_size=1024, d_model=128, n_layers=4, n_heads=4, n_kv_heads=2)
    assert m.d_ff is not None and m.d_ff % 64 == 0
    assert m.tie_embeddings is True
    assert m.n_kv_heads <= m.n_heads
    assert m.head_dim == 32


def test_model_config_rejects_bad_head_topology() -> None:
    with pytest.raises(ValidationError):
        ModelConfig(vocab_size=128, d_model=64, n_layers=2, n_heads=4, n_kv_heads=8)
    with pytest.raises(ValidationError):
        ModelConfig(vocab_size=128, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, unknown_field=1)  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        ModelConfig(vocab_size=128, d_model=65, n_layers=2, n_heads=4, n_kv_heads=2)


def test_config_rejects_unknown_keys() -> None:
    raw = base_config_dict()
    raw["train"] = {"max_steps": 10, "global_batch_size": 8, "micro_batch_size": 4, "lr_typo": 1.0}
    with pytest.raises(ValidationError):
        Config.model_validate(raw)


def test_tp_and_pp_cross_validation() -> None:
    raw = base_config_dict()
    raw["parallel"] = {"tensor_parallel_size": 3}
    raw["model"] = {**raw["model"], "d_model": 128, "n_heads": 4, "n_kv_heads": 2, "d_ff": 320}  # type: ignore[dict-item]
    with pytest.raises(ValidationError, match="divisible"):
        Config.model_validate(raw)

    raw = base_config_dict()
    raw["parallel"] = {"pipeline_parallel_size": 2}
    with pytest.raises(ValidationError, match="tie_embeddings"):
        Config.model_validate(raw)

    raw = base_config_dict()
    raw["parallel"] = {"pipeline_parallel_size": 8}
    raw["model"] = {**raw["model"], "tie_embeddings": False, "n_layers": 4}  # type: ignore[dict-item]
    with pytest.raises(ValidationError, match="n_layers"):
        Config.model_validate(raw)

    raw = base_config_dict()
    raw["parallel"] = {"data_parallel_backend": "fsdp2", "pipeline_parallel_size": 2}
    raw["model"] = {**raw["model"], "tie_embeddings": False}  # type: ignore[dict-item]
    with pytest.raises(ValidationError, match="fsdp2"):
        Config.model_validate(raw)


def test_train_config_validation() -> None:
    with pytest.raises(ValidationError):
        TrainConfig(global_batch_size=6, micro_batch_size=4)
    with pytest.raises(ValidationError):
        TrainConfig(max_steps=0)
    with pytest.raises(ValidationError):
        TrainConfig(lr=0.0)


def test_microbatch_plan() -> None:
    assert microbatch_plan(32, 4, dp_size=2) == 4
    assert microbatch_plan(16, 16, dp_size=1) == 1
    with pytest.raises(ValueError):
        microbatch_plan(10, 4, dp_size=1)
    with pytest.raises(ValueError):
        microbatch_plan(4, 8, dp_size=1)


def test_cosine_lr_schedule() -> None:
    kwargs = dict(lr=1e-3, min_lr=1e-4, warmup_steps=10, max_steps=110)
    assert cosine_lr(0, **kwargs) == pytest.approx(1e-4)
    assert cosine_lr(10, **kwargs) == pytest.approx(1e-3)
    assert cosine_lr(110, **kwargs) == pytest.approx(1e-4)
    # Monotonic decay after warm-up.
    values = [cosine_lr(step, **kwargs) for step in range(10, 111)]
    assert all(a >= b - 1e-12 for a, b in pairwise(values))


def test_resolve_precision() -> None:
    assert resolve_precision("fp16", "cpu") == "fp32"
    assert resolve_precision("bf16", "cpu") == "fp32"
    assert resolve_precision("fp32", "cuda") == "fp32"
    assert resolve_precision("fp16", "cuda") == "fp16"
    assert resolve_precision("bf16", "cuda") == "bf16"


def test_fingerprint_is_stable_and_sensitive() -> None:
    a = Config.model_validate(base_config_dict())
    b = Config.model_validate(base_config_dict())
    assert a.fingerprint() == b.fingerprint()
    raw = base_config_dict()
    raw["model"] = {**raw["model"], "d_model": 64}  # type: ignore[dict-item]
    c = Config.model_validate(raw)
    assert a.fingerprint() != c.fingerprint()
    assert len(a.fingerprint()) == 16


def test_load_config_and_overrides(tmp_path: Path) -> None:
    raw = base_config_dict()
    raw["model"] = {
        **raw["model"],  # type: ignore[dict-item]
        "d_model": 64,
        "n_heads": 4,
        "d_ff": 128,
    }
    config_path = tmp_path / "config.yaml"
    config = Config.model_validate(raw)
    config.to_yaml(config_path)
    loaded = load_config(config_path)
    assert loaded.model_dump() == config.model_dump()

    updated = load_config_with_overrides(
        config_path,
        ["train.max_steps=25", "parallel.tensor_parallel_size=2"],
    )
    assert updated.train.max_steps == 25
    assert updated.parallel.tensor_parallel_size == 2

    overridden = apply_overrides(raw, ["train.lr=0.5"])
    assert overridden["train"]["lr"] == 0.5  # type: ignore[index]

    with pytest.raises(SystemExit):
        apply_overrides(raw, ["not-a-key-value-pair"])
