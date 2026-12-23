"""Backend services for the ForgeLM Studio web UI.

The Studio is a local-first browser front-end over the existing training and
serving stack:

* discover exported checkpoints under ``runs/*/model`` and prepared datasets
  under ``data/*``;
* validate architecture + training payloads with the same pydantic ``Config``
  used by the CLI, and render a YAML preview;
* run one background single-process training job at a time as a subprocess of
  ``forgelm.train`` (logs, metrics and progress are polled by the browser);
* expose the committed benchmark evidence for the Benchmarks tab.

Nothing here bypasses the validated config system; the UI is a thin, friendly
front-end over ``Config``, ``forgelm.train`` and the OpenAI-style server.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from forgelm.config import Config, DataConfig, ModelConfig
from forgelm.data.tokenizer import ByteBPETokenizer

STUDIO_DIR = Path("runs") / "studio"
_PREVIEW_OUTPUT = (STUDIO_DIR / "preview").as_posix()
_ALLOWED_DEVICES = {"auto", "cpu", "cuda"}


class StudioValidationError(ValueError):
    """Validation failure carrying structured field errors for the UI."""

    def __init__(self, errors: list[dict[str, str]]) -> None:
        self.errors = errors
        super().__init__("; ".join(f"{e.get('loc', 'config')}: {e.get('msg', 'invalid')}" for e in errors))


def _rel(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def _slug(text: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_.-]+", "-", text.strip()).strip("-._")
    return cleaned[:40] or "studio"


def _label_for_model_dir(path: Path) -> str:
    # ``runs/tiny_gpu/model`` -> "tiny_gpu"; ``runs/tiny_gpu/checkpoints/best`` -> "tiny_gpu/best"
    if path.name == "model":
        return path.parent.name
    if path.parent.name == "checkpoints":
        return f"{path.parent.parent.name}/{path.name}"
    return path.name


def _model_sort_key(model: dict[str, Any]) -> tuple[int, float, int, int, str]:
    """Use trained models with the lowest recorded val loss first (exports before checkpoints)."""

    summary = model.get("summary")
    val_obj: object = summary.get("best_val_loss") if isinstance(summary, dict) else None
    has_val = isinstance(val_obj, (int, float)) and not isinstance(val_obj, bool)
    val = float(val_obj) if isinstance(val_obj, (int, float)) else float("inf")
    is_export = 0 if str(model.get("id", "")).endswith("/model") else 1
    return (
        0 if has_val else 1,
        val,
        is_export,
        -int(model.get("params", 0)),
        str(model.get("label", "")),
    )


def _format_validation_errors(exc: ValidationError) -> list[dict[str, str]]:
    errors: list[dict[str, str]] = []
    for err in exc.errors():
        loc = ".".join(str(p) for p in err.get("loc", ())) or "config"
        errors.append({"loc": loc, "msg": str(err.get("msg", "invalid value"))})
    return errors


def model_info(path: Path, root: Path) -> dict[str, Any] | None:
    """Read metadata for an exported model directory, or return ``None``."""

    config_path = path / "config.json"
    model_path = path / "model.pt"
    tokenizer_path = path / "tokenizer.json"
    if not (config_path.is_file() and model_path.is_file() and tokenizer_path.is_file()):
        return None
    try:
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        raw = (
            payload["model"]
            if isinstance(payload, dict) and isinstance(payload.get("model"), dict)
            else payload
        )
        cfg = ModelConfig.model_validate(raw)
    except Exception:
        return None

    summary: dict[str, Any] = {}
    for candidate in (path.parent / "summary.json", path.parent.parent / "summary.json"):
        if candidate.is_file():
            try:
                data = json.loads(candidate.read_text(encoding="utf-8"))
            except Exception:
                data = None
            if isinstance(data, dict):
                keys = (
                    "final_step",
                    "tokens_seen",
                    "best_val_loss",
                    "interrupted",
                    "wall_time_seconds",
                    "precision",
                )
                summary = {k: data[k] for k in keys if k in data}
                if summary:
                    break

    return {
        "id": _rel(path, root),
        "label": _label_for_model_dir(path),
        "path": _rel(path, root),
        "params": cfg.num_parameters(),
        "size_mb": round(model_path.stat().st_size / 1_000_000, 1),
        "config": cfg.model_dump(mode="json"),
        "summary": summary,
    }


def dataset_info(path: Path, root: Path) -> dict[str, Any] | None:
    """Read metadata for a prepared dataset directory, or return ``None``."""

    train_bin = path / "train.bin"
    val_bin = path / "val.bin"
    tokenizer_path = path / "tokenizer.json"
    if not (train_bin.is_file() and val_bin.is_file() and tokenizer_path.is_file()):
        return None

    meta: dict[str, Any] = {}
    meta_path = path / "meta.json"
    if meta_path.is_file():
        try:
            loaded = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                meta = loaded
        except Exception:
            meta = {}

    vocab_size = meta.get("vocab_size")
    if not isinstance(vocab_size, int):
        try:
            vocab_size = ByteBPETokenizer.from_file(tokenizer_path).vocab_size
        except Exception:
            return None
    dtype = str(meta.get("dtype", "uint16"))
    bytes_per_token = 4 if dtype == "uint32" else 2
    train_tokens = meta.get("num_train_tokens")
    if not isinstance(train_tokens, int):
        train_tokens = train_bin.stat().st_size // bytes_per_token
    val_tokens = meta.get("num_val_tokens")
    if not isinstance(val_tokens, int):
        val_tokens = val_bin.stat().st_size // bytes_per_token

    return {
        "id": _rel(path, root),
        "label": path.name,
        "path": _rel(path, root),
        "vocab_size": vocab_size,
        "eos_token_id": int(meta.get("eos_token_id", 256)),
        "dtype": dtype,
        "train_tokens": int(train_tokens),
        "val_tokens": int(val_tokens),
        "source": meta.get("dataset", path.name),
    }


def _latest_metric(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except Exception:
        return None
    for line in reversed(lines):
        if not line.strip():
            continue
        try:
            data = json.loads(line)
        except Exception:
            continue
        if isinstance(data, dict):
            return data
    return None


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return data if isinstance(data, dict) else None


def _metric_history(path: Path, *, limit: int = 240) -> list[dict[str, Any]]:
    """Return the most recent JSONL metric rows for sparklines in the UI."""

    if not path.is_file():
        return []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except Exception:
        return []
    rows: list[dict[str, Any]] = []
    for line in lines[-limit:]:
        if not line.strip():
            continue
        try:
            data = json.loads(line)
        except Exception:
            continue
        if isinstance(data, dict):
            rows.append(data)
    return rows


def _train_defaults(output_dir: str) -> dict[str, Any]:
    return {
        "seed": 42,
        "max_steps": 30,
        "global_batch_size": 8,
        "micro_batch_size": 4,
        "seq_len": 128,
        "lr": 1e-3,
        "min_lr": 1e-4,
        "warmup_steps": 5,
        "weight_decay": 0.1,
        "grad_clip": 1.0,
        "precision": "auto",
        "eval_interval": 10,
        "eval_iters": 2,
        "log_interval": 2,
        "save_interval": 30,
        "keep_last_k": 1,
        "output_dir": output_dir,
        "resume": False,
        "tensorboard": False,
    }


@dataclass
class TrainJob:
    id: str
    name: str
    output_dir: str
    config_path: str
    max_steps: int
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    returncode: int | None = None
    status: str = "running"
    model_id: str | None = None
    error: str | None = None
    stop_requested: bool = False
    log_lines: deque[str] = field(default_factory=lambda: deque(maxlen=300))
    process: subprocess.Popen[str] | None = None


class TrainJobManager:
    """Run at most one CLI training job in a background subprocess."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self._lock = threading.Lock()
        self._jobs: dict[str, TrainJob] = {}
        self._current_id: str | None = None

    def _job_dir(self, job: TrainJob) -> Path:
        return self.root / job.output_dir

    def start(
        self,
        *,
        config: Config,
        job_id: str,
        name: str,
        device: str,
    ) -> TrainJob:
        if device not in _ALLOWED_DEVICES:
            raise StudioValidationError(
                [{"loc": "device", "msg": f"must be one of {sorted(_ALLOWED_DEVICES)}"}]
            )

        with self._lock:
            current = self._jobs.get(self._current_id or "")
            if current is not None and current.status == "running":
                raise RuntimeError(f"Training job {current.id} is already running")

            output_rel = (STUDIO_DIR / job_id).as_posix()
            output_dir = self.root / output_rel
            output_dir.mkdir(parents=True, exist_ok=True)
            config_path = output_dir / "config.yaml"
            config.to_yaml(config_path)

            cmd = [
                sys.executable,
                "-m",
                "forgelm.train",
                "--config",
                _rel(config_path, self.root),
                "--device",
                device,
            ]
            env = os.environ.copy()
            env.setdefault("PYTHONUNBUFFERED", "1")
            env.setdefault("PYTHONIOENCODING", "utf-8")
            process = subprocess.Popen(
                cmd,
                cwd=str(self.root),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=env,
            )
            job = TrainJob(
                id=job_id,
                name=name,
                output_dir=output_rel,
                config_path=_rel(config_path, self.root),
                max_steps=config.train.max_steps,
                process=process,
            )
            self._jobs[job_id] = job
            self._current_id = job_id

        thread = threading.Thread(target=self._watch, args=(job, process), daemon=True)
        thread.start()
        return job

    def _watch(self, job: TrainJob, process: subprocess.Popen[str]) -> None:
        assert process.stdout is not None
        returncode: int | None
        try:
            for raw_line in process.stdout:
                line = raw_line.rstrip("\r\n")
                with self._lock:
                    job.log_lines.append(line)
            returncode = process.wait()
        except Exception as exc:  # pragma: no cover - defensive
            returncode = process.poll()
            with self._lock:
                job.error = f"Failed to read training output: {exc}"

        model_dir = self._job_dir(job) / "model"
        has_export = (model_dir / "config.json").is_file() and (model_dir / "model.pt").is_file()
        with self._lock:
            job.returncode = returncode
            job.finished_at = time.time()
            if job.stop_requested:
                job.status = "stopped"
            elif returncode == 0 and has_export:
                job.status = "completed"
                job.model_id = _rel(model_dir, self.root)
            else:
                job.status = "failed"
                if job.error is None:
                    tail = "\n".join(list(job.log_lines)[-8:]).strip()
                    job.error = tail or f"Training process exited with code {returncode}"
            if has_export and job.model_id is None:
                job.model_id = _rel(model_dir, self.root)

    def _snapshot(self, job: TrainJob) -> dict[str, Any]:
        with self._lock:
            log_tail = list(job.log_lines)[-160:]
            finished_at = job.finished_at
            started_at = job.started_at
            snapshot: dict[str, Any] = {
                "id": job.id,
                "name": job.name,
                "status": job.status,
                "started_at": started_at,
                "finished_at": finished_at,
                "elapsed_seconds": round((finished_at or time.time()) - started_at, 2),
                "returncode": job.returncode,
                "output_dir": job.output_dir,
                "config_path": job.config_path,
                "model_id": job.model_id,
                "max_steps": job.max_steps,
                "error": job.error,
                "log_tail": log_tail,
            }
        job_dir = self.root / job.output_dir
        snapshot["latest_metric"] = _latest_metric(job_dir / "metrics.jsonl")
        snapshot["metrics_tail"] = _metric_history(job_dir / "metrics.jsonl")
        snapshot["summary"] = _read_json(job_dir / "summary.json")
        return snapshot

    def status(self, job_id: str | None = None) -> dict[str, Any] | None:
        with self._lock:
            selected = job_id or self._current_id
            job = self._jobs.get(selected or "")
            if job is None:
                return None
        return self._snapshot(job)

    def stop(self) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(self._current_id or "")
            if job is None:
                return None
            if job.status == "running" and job.process is not None:
                job.stop_requested = True
                with contextlib.suppress(Exception):
                    job.process.terminate()
        return self._snapshot(job)

    def shutdown(self) -> None:
        """Best-effort cleanup used by tests / server shutdown."""

        with self._lock:
            jobs = list(self._jobs.values())
        for job in jobs:
            if job.status == "running" and job.process is not None:
                job.stop_requested = True
                with contextlib.suppress(Exception):
                    job.process.terminate()


class StudioService:
    """Registry, config validation, training jobs and benchmark evidence."""

    def __init__(self, root: Path, *, extra_model_paths: list[Path] | None = None) -> None:
        self.root = root.resolve()
        self.extra_model_paths = [Path(p) for p in (extra_model_paths or [])]
        self.jobs = TrainJobManager(self.root)

    # ------------------------------------------------------------------ registry
    def models(self) -> list[dict[str, Any]]:
        candidates: list[Path] = list(self.extra_model_paths)
        for pattern in (
            "runs/*/model",
            "runs/studio/*/model",
            "runs/*/checkpoints/best",
            "models/*",
        ):
            candidates.extend(self.root.glob(pattern))

        seen: set[Path] = set()
        entries: list[dict[str, Any]] = []
        for path in candidates:
            resolved = path.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            info = model_info(path, self.root)
            if info is not None:
                entries.append(info)
        entries.sort(key=_model_sort_key)
        return entries

    def find_model(self, model_id: str) -> dict[str, Any] | None:
        for entry in self.models():
            if entry["id"] == model_id:
                return entry
        # Allow selecting by absolute path only if it is already a registered model.
        resolved = Path(model_id).resolve()
        for entry in self.models():
            if (self.root / entry["path"]).resolve() == resolved:
                return entry
        return None

    def datasets(self) -> list[dict[str, Any]]:
        entries: list[dict[str, Any]] = []
        data_root = self.root / "data"
        if not data_root.is_dir():
            return entries
        for path in sorted(data_root.iterdir()):
            if not path.is_dir():
                continue
            info = dataset_info(path, self.root)
            if info is not None:
                entries.append(info)
        entries.sort(key=lambda d: str(d["label"]))
        return entries

    def find_dataset(self, dataset_id: str | None) -> dict[str, Any] | None:
        if not dataset_id:
            return None
        for entry in self.datasets():
            if entry["id"] == dataset_id or entry["label"] == dataset_id:
                return entry
        return None

    # ------------------------------------------------------------------ validation
    def _prepare_config(
        self, payload: dict[str, Any], *, output_dir: str
    ) -> tuple[Config | None, dict[str, Any] | None, list[dict[str, str]]]:
        errors: list[dict[str, str]] = []
        model_raw = payload.get("model")
        train_raw = payload.get("train") or {}
        if not isinstance(model_raw, dict):
            errors.append({"loc": "model", "msg": "model config object is required"})
            return None, None, errors
        if not isinstance(train_raw, dict):
            errors.append({"loc": "train", "msg": "train config object must be a mapping"})
            return None, None, errors
        if payload.get("parallel"):
            errors.append(
                {
                    "loc": "parallel",
                    "msg": (
                        "Studio trains one process (tp=1, pp=1, dp=1); for tensor or pipeline "
                        "parallel training edit a config and launch with torchrun."
                    ),
                }
            )
            return None, None, errors

        dataset = self.find_dataset(payload.get("dataset_id"))
        if dataset is None:
            available = ", ".join(d["id"] for d in self.datasets()) or "none found (run forgelm-prepare)"
            errors.append({"loc": "dataset_id", "msg": f"dataset not found; available: {available}"})

        data: DataConfig | None = None
        if dataset is not None:
            ds_path = Path(dataset["path"])
            data = DataConfig(
                train_bin=(ds_path / "train.bin").as_posix(),
                val_bin=(ds_path / "val.bin").as_posix(),
                tokenizer_path=(ds_path / "tokenizer.json").as_posix(),
                dtype=dataset["dtype"],
                eos_token_id=dataset["eos_token_id"],
            )

        merged_train = {**_train_defaults(output_dir), **train_raw}
        # Internal safety overrides: Studio jobs always start fresh in a new directory.
        merged_train["output_dir"] = output_dir
        merged_train["resume"] = False
        merged_train["tensorboard"] = False

        try:
            config = Config.model_validate(
                {
                    "model": model_raw,
                    "train": merged_train,
                    "parallel": {},
                    "data": data.model_dump(mode="json") if data is not None else None,
                }
            )
        except ValidationError as exc:
            errors.extend(_format_validation_errors(exc))
            return None, dataset, errors

        if dataset is not None and config.model.vocab_size != dataset["vocab_size"]:
            errors.append(
                {
                    "loc": "model.vocab_size",
                    "msg": (
                        f"must match tokenizer vocab_size ({dataset['vocab_size']}) "
                        f"for dataset '{dataset['label']}'"
                    ),
                }
            )
        if errors:
            return None, dataset, errors
        return config, dataset, []

    def validate(self, payload: dict[str, Any], *, output_dir: str = _PREVIEW_OUTPUT) -> dict[str, Any]:
        config, _dataset, errors = self._prepare_config(payload, output_dir=output_dir)
        if config is None:
            return {"valid": False, "errors": errors, "yaml": ""}

        tokens_per_step = config.train.global_batch_size * config.train.seq_len
        return {
            "valid": True,
            "errors": [],
            "params": config.model.num_parameters(),
            "head_dim": config.model.head_dim,
            "tokens_per_step": tokens_per_step,
            "total_tokens": tokens_per_step * config.train.max_steps,
            "grad_accum": config.train.global_batch_size // config.train.micro_batch_size,
            "yaml": yaml.safe_dump(config.model_dump(mode="json"), sort_keys=False),
        }

    # ------------------------------------------------------------------ training
    def start_training(self, payload: dict[str, Any]) -> dict[str, Any]:
        name = str(payload.get("name") or "studio")
        device = str(payload.get("device") or "auto")
        if device not in _ALLOWED_DEVICES:
            raise StudioValidationError([{"loc": "device", "msg": "device must be auto, cpu or cuda"}])

        slug = _slug(name)
        job_id = f"{slug}-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}"
        output_rel = (STUDIO_DIR / job_id).as_posix()
        config, _dataset, errors = self._prepare_config(payload, output_dir=output_rel)
        if config is None:
            raise StudioValidationError(errors)

        job = self.jobs.start(config=config, job_id=job_id, name=name, device=device)
        return self.jobs._snapshot(job)

    # ------------------------------------------------------------------ evidence
    def evidence(self) -> dict[str, Any]:
        results = self.root / "benchmarks" / "results"
        kaggle = _read_json(results / "kaggle_parallel.json") or {}
        extended = _read_json(results / "kaggle_parallel_extended.json") or {}

        raw_runs: list[dict[str, Any]] = []
        for source in (kaggle, extended):
            runs = source.get("runs")
            if isinstance(runs, list):
                raw_runs.extend(r for r in runs if isinstance(r, dict))
        ok_runs = [r for r in raw_runs if r.get("status") == "ok" and r.get("tokens_per_sec")]
        baseline_tok = max((float(r["tokens_per_sec"]) for r in ok_runs), default=0.0)
        # Official baseline is the `single` run, not max, if present.
        for r in ok_runs:
            if r.get("case") == "single":
                baseline_tok = float(r["tokens_per_sec"])
                break

        def _forge_row(run: dict[str, Any]) -> dict[str, Any]:
            ok = run.get("status") == "ok"
            tok = float(run["tokens_per_sec"]) if ok and run.get("tokens_per_sec") else None
            return {
                "case": run.get("case"),
                "world": run.get("world"),
                "tp": run.get("tp"),
                "pp": run.get("pp"),
                "dp": run.get("dp"),
                "backend": run.get("backend"),
                "schedule": run.get("schedule"),
                "status": run.get("status"),
                "step_ms_median": run.get("step_ms_median"),
                "tokens_per_sec": tok,
                "tflops_median": run.get("tflops_median"),
                "peak_mem_gb": run.get("peak_mem_gb"),
                "loss_first": run.get("train_loss_first"),
                "loss_last": run.get("train_loss_last"),
                "steps": run.get("steps_timed"),
                "scaling": (tok / baseline_tok) if tok and baseline_tok else None,
            }

        forgelm_rows = [_forge_row(r) for r in raw_runs]

        mc_dir = results / "megatron_core"
        mc_rows: list[dict[str, Any]] = []
        mc_by_case: dict[str, dict[str, Any]] = {}
        mc_single_ms: float | None = None
        for case in ("single", "ddp2", "tp2", "pp2"):
            data = _read_json(mc_dir / f"{case}.json")
            if data is None:
                continue
            ms = data.get("step_ms_median")
            if case == "single" and isinstance(ms, (int, float)):
                mc_single_ms = float(ms)
            row = {
                "case": case,
                "status": data.get("status"),
                "step_ms_median": ms,
                "tokens_per_sec": data.get("tokens_per_sec"),
                "tflops_est": data.get("tflops_est"),
                "peak_mem_gb": data.get("peak_mem_gb"),
                "loss_first": data.get("train_loss_first"),
                "loss_last": data.get("train_loss_last"),
                "master_weights": data.get("master_weights"),
                "loss_finite": data.get("loss_finite"),
                "scaling": None,
            }
            mc_rows.append(row)
            mc_by_case[case] = row
        for row in mc_rows:
            ms = row.get("step_ms_median")
            if mc_single_ms and isinstance(ms, (int, float)) and ms > 0:
                row["scaling"] = mc_single_ms / float(ms)

        forge_by_case = {r["case"]: r for r in forgelm_rows if isinstance(r.get("case"), str)}
        comparison: list[dict[str, Any]] = []
        for case in ("single", "ddp2", "tp2", "pp2"):
            f = forge_by_case.get(case, {})
            m = mc_by_case.get(case, {})
            f_ms = f.get("step_ms_median")
            m_ms = m.get("step_ms_median")
            comparison.append(
                {
                    "case": case,
                    "forgelm_ms": f_ms,
                    "mc_ms": m_ms,
                    "mc_vs_forgelm": (
                        float(m_ms) / float(f_ms)
                        if isinstance(m_ms, (int, float)) and isinstance(f_ms, (int, float)) and f_ms
                        else None
                    ),
                    "forgelm_scaling": f.get("scaling"),
                    "mc_scaling": m.get("scaling"),
                    "forgelm_peak_gb": f.get("peak_mem_gb"),
                    "mc_peak_gb": m.get("peak_mem_gb"),
                    "forgelm_tok_s": f.get("tokens_per_sec"),
                    "mc_tok_s": m.get("tokens_per_sec"),
                }
            )

        env = {
            "gpus": kaggle.get("gpus", []),
            "torch": kaggle.get("torch"),
            "cuda": kaggle.get("cuda"),
            "python": kaggle.get("python"),
            "params": kaggle.get("params"),
            "steps": kaggle.get("steps"),
        }
        return {
            "environment": env,
            "forgelm": forgelm_rows,
            "megatron_core": mc_rows,
            "comparison": comparison,
            "caveats": [
                "Megatron-Core 0.21.0 ran with get_gpt_layer_local_spec(): plain PyTorch eager "
                "bmm+softmax attention, no Transformer Engine or fused softmax. ForgeLM uses "
                "F.scaled_dot_product_attention, so per-step speed is not a kernel-for-kernel comparison.",
                "Megatron-Core generates uniform random tokens from vocab 1024 (loss near ln(1024)=6.931), "
                "while ForgeLM trains on TinyShakespeare; losses are not comparable across stacks.",
                "ForgeLM TFLOP/s includes the causal-attention term in its estimator; the MC JSON uses plain "
                "6*N*T. Do not compare TFLOP/s directly.",
            ],
            "pending": [
                "2D/3D NCCL throughput: tp2pp2 (4 ranks) and tp2pp2dp2 (8 ranks) exited 1 on the 2-GPU "
                "Kaggle node. 3D is proven functionally by the 8-process CPU/gloo smoke test.",
                "Docker image build remains unverified on the dev laptop (Docker daemon stopped).",
            ],
        }
