"""CLI entry point: ``forgelm-train --config configs/... [--set key=value ...]``.

Launch examples::

    # single GPU / CPU
    forgelm-train --config configs/tiny_gpu.yaml

    # 2 processes, DDP on CPU (gloo)
    torchrun --standalone --nproc_per_node=2 -m forgelm.train --config configs/tiny_cpu_ddp.yaml

    # 2 GPUs, tensor parallel (NCCL)
    torchrun --standalone --nproc_per_node=2 -m forgelm.train --config configs/tiny_gpu_tp2.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import yaml

from forgelm.config import Config
from forgelm.parallel.distributed import destroy_distributed, init_distributed
from forgelm.training.trainer import Trainer
from forgelm.utils import get_logger


def apply_overrides(raw: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    """Apply dotted ``key.subkey=value`` overrides (YAML-parsed values)."""

    for item in overrides:
        if "=" not in item:
            raise SystemExit(f"--set expects key=value, got: {item!r}")
        key, raw_value = item.split("=", 1)
        keys = [part for part in key.strip().split(".") if part]
        if not keys:
            raise SystemExit(f"Invalid override key: {item!r}")
        node: dict[str, Any] = raw
        for part in keys[:-1]:
            child = node.get(part)
            if not isinstance(child, dict):
                child = {}
                node[part] = child
            node = child
        node[keys[-1]] = yaml.safe_load(raw_value)
    return raw


def load_config_with_overrides(path: str | Path, overrides: list[str] | None = None) -> Config:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise SystemExit(f"Config file {path} must contain a YAML mapping")
    if overrides:
        raw = apply_overrides(raw, overrides)
    return Config.model_validate(raw)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="forgelm-train", description="Train a GPT model with ForgeLM")
    parser.add_argument("--config", required=True, help="YAML experiment config")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override a config value (repeatable), e.g. --set train.max_steps=20",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Force CPU training (useful for multi-process CPU/gloo runs on a GPU laptop)",
    )
    args = parser.parse_args(argv)
    config = load_config_with_overrides(args.config, args.overrides)

    log = get_logger("forgelm.train")
    log.info("Config %s | fingerprint %s", args.config, config.fingerprint())

    ctx, groups = init_distributed(
        tp_size=config.parallel.tensor_parallel_size,
        pp_size=config.parallel.pipeline_parallel_size,
        device=None if args.device == "auto" else args.device,
    )
    try:
        trainer = Trainer(config, ctx=ctx, groups=groups)
        trainer.train()
    finally:
        destroy_distributed()


if __name__ == "__main__":
    main()
