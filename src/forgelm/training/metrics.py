"""Training metrics: JSONL, TensorBoard/W&B (optional), throughput and MFU."""

from __future__ import annotations

import contextlib
import json
import math
import time
from pathlib import Path
from typing import Any

from forgelm.config import ModelConfig

# Dense low-precision peak FLOP/s for common datacenter GPUs (used for MFU only).
PEAK_FLOPS: dict[str, float] = {
    "NVIDIA A100-SXM4-40GB": 312e12,
    "NVIDIA A100-SXM4-80GB": 312e12,
    "NVIDIA A100-PCIE-40GB": 312e12,
    "NVIDIA A100 80GB PCIe": 312e12,
    "Tesla T4": 65e12,
    "NVIDIA T4": 65e12,
    "NVIDIA L4": 121e12,
    "NVIDIA H100 80GB HBM3": 989e12,
    "NVIDIA H100 PCIe": 756e12,
    "NVIDIA H200": 989e12,
}


def peak_flops_for(device_name: str) -> float | None:
    """Peak dense FLOP/s for a known device name, else ``None``."""

    if device_name in PEAK_FLOPS:
        return PEAK_FLOPS[device_name]
    for key, value in PEAK_FLOPS.items():
        if key in device_name or device_name in key:
            return value
    return None


def flops_per_token(model_config: ModelConfig, seq_len: int) -> float:
    """Approximate training FLOPs per token (forward + backward).

    ``6 * N`` dense parameter FLOPs plus the causal-attention term
    ``12 * n_layers * seq_len * d_model`` (Megatron-LM style accounting,
    ignoring the causal triangular savings).
    """

    return 6.0 * model_config.num_parameters() + 12.0 * model_config.n_layers * seq_len * model_config.d_model


class MetricsLogger:
    """Writes scalar metrics to JSONL and optionally TensorBoard / W&B."""

    def __init__(
        self,
        output_dir: str | Path,
        *,
        enabled: bool = True,
        tensorboard: bool = False,
        wandb_project: str | None = None,
        run_name: str | None = None,
        config: dict[str, Any] | None = None,
    ) -> None:
        self.enabled = enabled
        self.output_dir = Path(output_dir)
        self.jsonl_path = self.output_dir / "metrics.jsonl"
        self._tb_writer: Any = None
        self._wandb_run: Any = None
        if not enabled:
            return
        self.output_dir.mkdir(parents=True, exist_ok=True)
        if tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter

                self._tb_writer = SummaryWriter(log_dir=str(self.output_dir / "tensorboard"))
            except Exception as exc:  # pragma: no cover - optional dep
                print(f"[forgelm] TensorBoard disabled: {exc}")
        if wandb_project:
            try:
                import wandb

                self._wandb_run = wandb.init(
                    project=wandb_project, name=run_name, config=config, resume="allow"
                )
            except Exception as exc:  # pragma: no cover - optional dep/network
                print(f"[forgelm] W&B disabled: {exc}")

    def log(self, metrics: dict[str, Any], step: int) -> None:
        if not self.enabled:
            return
        record = {"step": step, "time": time.time(), **metrics}
        with self.jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, default=_json_default) + "\n")
        scalars = {
            k: float(v) for k, v in record.items() if isinstance(v, (int, float)) and math.isfinite(float(v))
        }
        if self._tb_writer is not None:
            for key, value in scalars.items():
                if key != "step":
                    self._tb_writer.add_scalar(key, value, step)
        if self._wandb_run is not None:
            with contextlib.suppress(Exception):  # pragma: no cover - optional dep/network
                self._wandb_run.log(scalars, step=step)

    def close(self) -> None:
        if self._tb_writer is not None:
            self._tb_writer.flush()
            self._tb_writer.close()
            self._tb_writer = None
        if self._wandb_run is not None:
            with contextlib.suppress(Exception):  # pragma: no cover - optional dep/network
                self._wandb_run.finish()
            self._wandb_run = None


def _json_default(value: Any) -> Any:
    try:
        return float(value)
    except Exception:
        return str(value)
