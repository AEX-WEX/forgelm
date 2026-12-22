from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from conftest import assert_state_close, make_train_config
from forgelm.parallel.distributed import DistributedContext
from forgelm.parallel.mappings import ParallelGroups
from forgelm.training.trainer import Trainer


def _train_once(config) -> tuple[list[dict], dict[str, torch.Tensor]]:
    ctx = DistributedContext(
        rank=0,
        world_size=1,
        local_rank=0,
        device=torch.device("cpu"),
        backend="gloo",
        initialized=False,
    )
    trainer = Trainer(config, ctx=ctx, groups=ParallelGroups.trivial())
    trainer.train()
    out = Path(config.train.output_dir)
    metrics = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    state = torch.load(out / "model" / "model.pt", map_location="cpu", weights_only=True)["model"]
    return metrics, state


def _train_losses(metrics: list[dict]) -> dict[int, float]:
    return {int(m["step"]): float(m["train/loss"]) for m in metrics if "train/loss" in m}


def test_interrupted_training_resumes_identically(tmp_path: Path, tiny_bins: dict[str, object]) -> None:
    full_dir = tmp_path / "full"
    resumed_dir = tmp_path / "resumed"
    common = dict(train_bin=str(tiny_bins["train_bin"]), val_bin=str(tiny_bins["val_bin"]))

    full_cfg = make_train_config(
        output_dir=str(full_dir), max_steps=4, save_interval=2, resume=False, **common
    )
    full_metrics, full_state = _train_once(full_cfg)

    part_cfg = make_train_config(
        output_dir=str(resumed_dir), max_steps=2, save_interval=2, resume=False, **common
    )
    _train_once(part_cfg)
    assert (resumed_dir / "checkpoints" / "step_000002" / "meta.pt").is_file()
    assert (resumed_dir / "checkpoints" / "latest.txt").read_text().strip() == "step_000002"

    cont_cfg = make_train_config(
        output_dir=str(resumed_dir), max_steps=4, save_interval=2, resume=True, **common
    )
    cont_metrics, cont_state = _train_once(cont_cfg)

    full_losses = _train_losses(full_metrics)
    cont_losses = _train_losses(cont_metrics)
    assert set(full_losses) == {1, 2, 3, 4}
    assert set(cont_losses) == {1, 2, 3, 4}
    for step in (1, 2, 3, 4):
        assert cont_losses[step] == pytest.approx(full_losses[step], abs=1e-5), (
            f"loss mismatch at step {step}"
        )
    assert_state_close(full_state, cont_state, atol=1e-6)

    summary = json.loads((resumed_dir / "summary.json").read_text())
    assert summary["final_step"] == 4
    assert summary["tokens_seen"] == 4 * 8 * 16
    import yaml

    saved_config = yaml.safe_load((resumed_dir / "config.yaml").read_text(encoding="utf-8"))
    assert saved_config["train"]["max_steps"] == 4


def test_resume_rejects_incompatible_config(tmp_path: Path, tiny_bins: dict[str, object]) -> None:
    out_dir = tmp_path / "run"
    common = dict(train_bin=str(tiny_bins["train_bin"]), val_bin=str(tiny_bins["val_bin"]))
    _train_once(
        make_train_config(output_dir=str(out_dir), max_steps=2, save_interval=2, resume=True, **common)
    )

    # Different parallel configuration => different run fingerprint => refuse to resume.
    from forgelm.config import ParallelConfig

    changed = make_train_config(output_dir=str(out_dir), max_steps=4, save_interval=2, resume=True, **common)
    changed = changed.model_copy(update={"parallel": ParallelConfig(tensor_parallel_size=2)})
    with pytest.raises(RuntimeError, match="fingerprint"):
        _train_once(changed)


def test_training_metrics_parse(tmp_path: Path, tiny_bins: dict[str, object]) -> None:
    out_dir = tmp_path / "metrics"
    cfg = make_train_config(
        output_dir=str(out_dir),
        max_steps=4,
        eval_interval=2,
        save_interval=2,
        resume=False,
        train_bin=str(tiny_bins["train_bin"]),
        val_bin=str(tiny_bins["val_bin"]),
    )
    metrics, _ = _train_once(cfg)
    steps = [m for m in metrics if "train/loss" in m]
    assert len(steps) == 4
    assert all("train/grad_norm" in m and "perf/tokens_per_sec" in m for m in steps)
    evals = [m for m in metrics if "eval/loss" in m]
    assert [m["step"] for m in evals] == [2, 4]
    assert all(m["eval/perplexity"] > 1.0 for m in evals)
    # Checkpoint pruning keeps only the newest keep_last_k=2 step dirs.
    step_dirs = sorted(p.name for p in (out_dir / "checkpoints").iterdir() if p.name.startswith("step_"))
    assert step_dirs == ["step_000002", "step_000004"]
