"""CPU data-parallel scaling benchmark using real ``torchrun`` worker processes.

Launches ``torch.distributed.run --standalone --nproc_per_node={1,2,4}`` with
``forgelm.train --device cpu`` (gloo backend, DDP) on a fixed global batch, then
reports steady-state step time, tokens/s and scaling efficiency relative to the
single-process run.

Why CPU? The development laptop has a single 4 GB GPU, so multi-rank *multi-GPU*
behaviour (NCCL) cannot be measured locally. The same launcher, trainer and DDP
wrapping are exercised here over gloo; the 2x T4 Kaggle notebook repeats the
experiment with NCCL.

    python benchmarks/bench_cpu_scaling.py
    python benchmarks/bench_cpu_scaling.py --world-sizes 1,2,4 --steps 12
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
import yaml


def _parse_world_sizes(value: str) -> list[int]:
    return [int(v) for v in value.split(",") if v.strip()]


def _run_one(
    *,
    config_path: Path,
    world_size: int,
    steps: int,
    warmup_steps: int,
    run_dir: Path,
    log_path: Path,
    threads: int,
    timeout: int,
) -> subprocess.CompletedProcess[str] | None:
    run_dir.mkdir(parents=True, exist_ok=True)
    # Remove stale metrics so the parser never reads an earlier run.
    metrics_file = run_dir / "metrics.jsonl"
    if metrics_file.exists():
        metrics_file.unlink()
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nnodes=1",
        f"--nproc_per_node={world_size}",
        "-m",
        "forgelm.train",
        "--device",
        "cpu",
        "--config",
        str(config_path),
        "--set",
        f"train.output_dir={run_dir.as_posix()}",
        "--set",
        f"train.max_steps={steps}",
        "--set",
        "train.log_interval=1",
        "--set",
        "train.eval_interval=100000",
        "--set",
        "train.save_interval=100000",
        "--set",
        "train.resume=false",
        "--set",
        "train.tensorboard=false",
        "--set",
        f"train.warmup_steps={warmup_steps}",
    ]
    env = os.environ.copy()
    thread_vars = ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]
    for var in thread_vars:
        env[var] = str(threads)
    env["PYTHONUNBUFFERED"] = "1"
    started = time.perf_counter()
    with log_path.open("w", encoding="utf-8", errors="replace") as log_file:
        try:
            proc = subprocess.run(
                cmd,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                env=env,
                timeout=timeout,
                cwd=str(Path.cwd()),
                check=False,
            )
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            log_file.write(f"\n[bench_cpu_scaling] TIMEOUT after {timeout}s\n")
            rc = -9
    elapsed = time.perf_counter() - started
    print(
        f"[bench_cpu_scaling] world={world_size} threads/rank={threads} exit={rc} wall={elapsed:.1f}s log={log_path.name}"
    )
    return None if rc != 0 else proc


def _summarize(
    metrics_file: Path,
    *,
    world_size: int,
    threads: int,
    skip_steps: int,
    global_batch_size: int,
    seq_len: int,
    micro_batch_size: int,
) -> dict[str, Any]:
    rows = []
    if metrics_file.is_file():
        for line in metrics_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if "train/loss" in row and "perf/step_time_ms" in row:
                rows.append(row)
    if not rows:
        raise RuntimeError(f"No training metrics found in {metrics_file}")
    steady = [r for r in rows if int(r["step"]) > skip_steps] or rows
    step_ms = [float(r["perf/step_time_ms"]) for r in steady]
    median_ms = statistics.median(step_ms)
    tokens_per_step = global_batch_size * seq_len
    first = float(rows[0]["train/loss"])
    last = float(rows[-1]["train/loss"])
    return {
        "world_size": world_size,
        "threads_per_rank": threads,
        "micro_batch_size": micro_batch_size,
        "grad_accum_steps": global_batch_size // (micro_batch_size * world_size),
        "tokens_per_step": tokens_per_step,
        "steps_timed": len(step_ms),
        "step_ms_median": round(median_ms, 2),
        "step_ms_min": round(min(step_ms), 2),
        "step_ms_max": round(max(step_ms), 2),
        "tokens_per_sec": round(tokens_per_step / (median_ms / 1000.0), 1),
        "train_loss_first": round(first, 4),
        "train_loss_last": round(last, 4),
        "status": "ok",
    }


def render_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# CPU data-parallel scaling (gloo, `torchrun`)",
        "",
        f"- Generated: {payload['created_at']}",
        f"- Host: {payload['host']} — {payload['cpu_count_logical']} logical CPUs, {payload['cpu_count_physical']} physical cores, torch {payload['torch']}",
        f"- Config: `{payload['config_path']}` — {payload['params']:,} params, global batch {payload['global_batch_size']} × seq {payload['seq_len']} = {payload['global_batch_size'] * payload['seq_len']} tokens/step, fp32",
        f"- Steps: {payload['steps']} measured per world size ({payload['warmup_steps']} warm-up steps dropped from timing)",
        "",
        "| world size | threads/rank | grad-accum | tokens/step | median step ms | min–max ms | tokens/s | speedup vs 1 proc | scaling efficiency | train loss first → last |",
        "|---:|---:|---:|---:|---:|---|---:|---:|---:|---|",
    ]
    base = payload["baseline_tokens_per_sec"]
    for r in payload["runs"]:
        if r.get("status") != "ok":
            lines.append(
                f"| {r['world_size']} | {r['threads_per_rank']} | — | — | — | — | — | — | — | {r.get('status')} |"
            )
            continue
        speedup = r["tokens_per_sec"] / base if base else float("nan")
        eff = speedup / r["world_size"] * 100.0
        lines.append(
            f"| {r['world_size']} | {r['threads_per_rank']} | {r['grad_accum_steps']} | {r['tokens_per_step']} | "
            f"{r['step_ms_median']:.1f} | {r['step_ms_min']:.1f}–{r['step_ms_max']:.1f} | {r['tokens_per_sec']:,.0f} | "
            f"{speedup:.2f}× | {eff:.1f}% | {r['train_loss_first']} → {r['train_loss_last']} |"
        )
    lines += [
        "",
        "Notes:",
        "",
        "- The model is tiny (1.8M params) and step time on CPU is dominated by Python/optimizer overhead and memory bandwidth,",
        "  so scaling efficiency is bounded by more than FLOPs. The benchmark is a *correctness-of-plumbing* and",
        "  *relative throughput* check that real multi-process DDP runs, not a claim about GPU scaling.",
        "- `OMP_NUM_THREADS` is divided evenly across ranks (parent default threads // world size) to avoid oversubscription.",
        "- Grad-accum drops (4 → 2 → 1) as world size grows so every world size processes the identical global batch per step.",
        "  At world=1 each process runs 4 microbatches sequentially with 14 intra-op threads; for tiny matrices that much",
        "  intra-op parallelism is inefficient, so super-linear speedups (>100% efficiency) are possible at fixed global batch.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", default="configs/tiny_cpu_ddp.yaml")
    parser.add_argument("--world-sizes", default="1,2,4")
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--warmup-steps", type=int, default=2)
    parser.add_argument("--out-dir", default="runs/bench_cpu_ddp")
    parser.add_argument("--results-json", default="benchmarks/results/cpu_ddp_scaling.json")
    parser.add_argument("--results-md", default="benchmarks/results/cpu_ddp_scaling.md")
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument(
        "--threads-per-rank", type=int, default=None, help="Override; default = torch threads // world_size"
    )
    args = parser.parse_args(argv)

    config_path = Path(args.config)
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    model_cfg = raw["model"]
    train_cfg = raw["train"]
    global_batch_size = int(train_cfg["global_batch_size"])
    micro_batch_size = int(train_cfg["micro_batch_size"])
    seq_len = int(train_cfg["seq_len"])
    params = int(raw.get("params_estimate", 0)) or None

    # Analytic parameter count of the configured model (matches ModelConfig.num_parameters).
    from forgelm.config import ModelConfig

    params = ModelConfig.model_validate(model_cfg).num_parameters()

    world_sizes = _parse_world_sizes(args.world_sizes)
    default_threads = torch.get_num_threads()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = out_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    runs: list[dict[str, Any]] = []
    for world in world_sizes:
        threads = args.threads_per_rank or max(1, default_threads // world)
        run_dir = out_dir / f"world_{world}"
        log_path = logs_dir / f"world_{world}.log"
        proc = _run_one(
            config_path=config_path,
            world_size=world,
            steps=args.steps,
            warmup_steps=args.warmup_steps,
            run_dir=run_dir,
            log_path=log_path,
            threads=threads,
            timeout=args.timeout,
        )
        if proc is None:
            runs.append({"world_size": world, "threads_per_rank": threads, "status": "failed (see log)"})
            continue
        summary = _summarize(
            run_dir / "metrics.jsonl",
            world_size=world,
            threads=threads,
            skip_steps=args.warmup_steps,
            global_batch_size=global_batch_size,
            seq_len=seq_len,
            micro_batch_size=micro_batch_size,
        )
        summary["log"] = str(log_path)
        runs.append(summary)

    ok_runs = [r for r in runs if r.get("status") == "ok"]
    baseline = next((r["tokens_per_sec"] for r in ok_runs if r["world_size"] == 1), None)
    if baseline is None and ok_runs:
        baseline = min(r["tokens_per_sec"] for r in ok_runs)
    payload: dict[str, Any] = {
        "created_at": datetime.now(UTC).isoformat(),
        "host": os.environ.get("COMPUTERNAME", "unknown"),
        "platform": sys.platform,
        "cpu_count_logical": os.cpu_count(),
        "torch": torch.__version__,
        "config_path": args.config,
        "params": params,
        "global_batch_size": global_batch_size,
        "micro_batch_size": micro_batch_size,
        "seq_len": seq_len,
        "steps": args.steps,
        "warmup_steps": args.warmup_steps,
        "default_threads_single_proc": default_threads,
        "baseline_tokens_per_sec": baseline,
        "runs": runs,
    }
    try:
        import psutil

        payload["cpu_count_physical"] = psutil.cpu_count(logical=False)
    except Exception:
        payload["cpu_count_physical"] = "n/a"
    try:
        import subprocess as _sp

        payload["cpu_model"] = (
            _sp.check_output(["wmic", "cpu", "get", "name"], text=True).splitlines()[1].strip()
            if sys.platform == "win32"
            else "n/a"
        )
    except Exception:
        payload["cpu_model"] = "n/a"

    out_json = Path(args.results_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    out_md = Path(args.results_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(render_markdown(payload), encoding="utf-8")
    print(f"[bench_cpu_scaling] wrote {out_json} and {out_md}")


if __name__ == "__main__":
    main()
