"""Multi-GPU parallelism benchmark orchestrator (designed for Kaggle 2x T4).

Runs the same ForgeLM model/training step across parallelism layouts by
launching ``torch.distributed.run`` (NCCL) with different ``--set`` overrides
and collects steady-state throughput, peak memory and loss into JSON + Markdown.

Cases (default 2x T4 set):

============  ====  ==  ==  ==  ==========  ============  =====================================
case          rank  TP  PP  DP  backend     ranks/GPU     purpose
============  ====  ==  ==  ==  ==========  ============  =====================================
single        1     1   1   1   ddp         <=1           baseline
ddp2          2     1   1   2   ddp         1             data parallel
fsdp2         2     1   1   2   fsdp2       1             sharded data parallel (ZeRO-3 style)
tp2           2     2   1   1   ddp         1             tensor parallel (Megatron MLP/attention sharding)
pp2           2     1   2   1   ddp         1             pipeline parallel (1F1B)
tp2pp2        4     2   2   1   ddp         2 (2 GPUs)    functional 2D check (oversubscribed)
tp2pp2dp2     8     2   2   2   ddp         4 (2 GPUs)    functional 3D check (oversubscribed) — off by default
============  ====  ==  ==  ==  ==========  ============  =====================================

On 2x T4 only cases with at most one rank per GPU are meaningful for *throughput*.
``tp2pp2`` / ``tp2pp2dp2`` run the real code paths (all-reduce, P2P pipeline sends,
manual pipeline DP gradient all-reduce) but oversubscribe the GPUs, so they are
reported as functional/correctness runs only. On a node with >= 8 GPUs use
``--include-3d --no-oversubscribe-filter`` to measure 3D parallelism properly.

Usage (Kaggle cell)::

    !python benchmarks/kaggle_parallel_bench.py --config configs/kaggle/bench_base.yaml --steps 40
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class Case:
    name: str
    nproc: int
    tp: int = 1
    pp: int = 1
    backend: str = "ddp"
    schedule: str = "1f1b"
    note: str = ""

    @property
    def world(self) -> int:
        return self.nproc

    @property
    def dp(self) -> int:
        return self.nproc // (self.tp * self.pp)


CASES: dict[str, Case] = {
    "single": Case("single", 1, note="1 GPU baseline"),
    "ddp2": Case("ddp2", 2, note="DDP over 2 GPUs"),
    "fsdp2": Case("fsdp2", 2, backend="fsdp2", note="FSDP2 (fully_shard) over 2 GPUs"),
    "tp2": Case("tp2", 2, tp=2, note="tensor parallel, 2-way"),
    "pp2": Case("pp2", 2, pp=2, note="pipeline parallel, 2 stages (1F1B)"),
    "pp2_gpipe": Case("pp2_gpipe", 2, pp=2, schedule="gpipe", note="pipeline parallel, 2 stages (GPipe)"),
    "tp2pp2": Case("tp2pp2", 4, tp=2, pp=2, note="2D TP x PP, 4 ranks"),
    "tp2pp2dp2": Case("tp2pp2dp2", 8, tp=2, pp=2, note="3D TP x PP x DP, 8 ranks"),
}

DEFAULT_CASES = "single,ddp2,fsdp2,tp2,pp2"
EXTENDED_CASES = "single,ddp2,fsdp2,tp2,pp2,pp2_gpipe,tp2pp2,tp2pp2dp2"


def _gpu_inventory() -> list[dict[str, Any]]:
    try:
        import torch

        if not torch.cuda.is_available():
            return []
        return [
            {
                "index": i,
                "name": torch.cuda.get_device_name(i),
                "total_mem_gb": round(torch.cuda.get_device_properties(i).total_memory / 2**30, 2),
                "capability": ".".join(str(v) for v in torch.cuda.get_device_capability(i)),
            }
            for i in range(torch.cuda.device_count())
        ]
    except Exception:
        return []


def _run_case(
    case: Case,
    *,
    config_path: Path,
    steps: int,
    out_dir: Path,
    logs_dir: Path,
    timeout: int,
    precision: str | None,
    gpu_count: int,
) -> dict[str, Any]:
    run_dir = out_dir / case.name
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_file = run_dir / "metrics.jsonl"
    if metrics_file.exists():
        metrics_file.unlink()
    log_path = logs_dir / f"{case.name}.log"

    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nnodes=1",
        f"--nproc_per_node={case.nproc}",
        "-m",
        "forgelm.train",
        "--device",
        "cuda",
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
        f"parallel.tensor_parallel_size={case.tp}",
        "--set",
        f"parallel.pipeline_parallel_size={case.pp}",
        "--set",
        f"parallel.data_parallel_backend={case.backend}",
        "--set",
        f"parallel.pipeline_schedule={case.schedule}",
    ]
    if precision:
        cmd += ["--set", f"train.precision={precision}"]

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    started = time.perf_counter()
    timed_out = False
    with log_path.open("w", encoding="utf-8", errors="replace") as log_file:
        log_file.write("$ " + " ".join(cmd) + "\n\n")
        log_file.flush()
        try:
            proc = subprocess.run(
                cmd, stdout=log_file, stderr=subprocess.STDOUT, env=env, timeout=timeout, check=False
            )
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            timed_out = True
            rc = -9
            log_file.write(f"\n[bench] TIMEOUT after {timeout}s\n")
    wall = time.perf_counter() - started
    ranks_per_gpu = math.ceil(case.nproc / max(1, gpu_count)) if gpu_count else None
    functional_only = bool(gpu_count and case.nproc > gpu_count)

    base: dict[str, Any] = {
        "case": case.name,
        "world": case.world,
        "tp": case.tp,
        "pp": case.pp,
        "dp": case.dp,
        "backend": case.backend,
        "schedule": case.schedule if case.pp > 1 else "none",
        "nproc": case.nproc,
        "ranks_per_gpu": ranks_per_gpu,
        "functional_only": functional_only,
        "note": case.note,
        "exit_code": rc,
        "wall_seconds": round(wall, 1),
        "log": str(log_path),
    }
    if timed_out:
        base["status"] = "timeout"
        return base
    if rc != 0 or not metrics_file.is_file():
        base["status"] = f"failed (exit {rc})"
        return base

    rows = [
        json.loads(line) for line in metrics_file.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    train_rows = [r for r in rows if "train/loss" in r and "perf/step_time_ms" in r]
    if not train_rows:
        base["status"] = "no metrics"
        return base
    # Drop the first 20% of steps (CUDA/NCCL warm-up, allocator growth) but keep at least 3.
    drop = max(0, min(len(train_rows) // 5, len(train_rows) - 3))
    steady = train_rows[drop:]
    step_ms = [float(r["perf/step_time_ms"]) for r in steady]
    tokens_per_step = int(train_rows[0]["tokens_seen"]) if len(train_rows) == 1 else None
    if tokens_per_step is None:
        tokens_per_step = int(train_rows[1]["tokens_seen"]) - int(train_rows[0]["tokens_seen"])
    median_ms = statistics.median(step_ms)
    peak_mem = max(float(r.get("perf/peak_mem_gb", 0.0)) for r in train_rows)
    tflops = [float(r.get("perf/tflops", 0.0)) for r in steady]
    base.update(
        {
            "status": "ok",
            "steps_timed": len(step_ms),
            "tokens_per_step": tokens_per_step,
            "step_ms_median": round(median_ms, 2),
            "step_ms_min": round(min(step_ms), 2),
            "step_ms_max": round(max(step_ms), 2),
            "tokens_per_sec": round(tokens_per_step / (median_ms / 1000.0), 1),
            "tflops_median": round(statistics.median(tflops), 3) if tflops else None,
            "peak_mem_gb": round(peak_mem, 3),
            "train_loss_first": round(float(train_rows[0]["train/loss"]), 4),
            "train_loss_last": round(float(train_rows[-1]["train/loss"]), 4),
            "nnodes_nproc": case.nproc,
        }
    )
    return base


def render_markdown(payload: dict[str, Any]) -> str:
    gpus = payload.get("gpus") or []
    gpu_desc = (
        ", ".join(
            f"{g['name']} ({g['total_mem_gb']} GB, sm_{g['capability'].replace('.', '')})" for g in gpus
        )
        or "no GPU detected"
    )
    lines = [
        "# Multi-GPU parallelism benchmark (Kaggle 2x T4 unless noted)",
        "",
        f"- Generated: {payload['created_at']}",
        f"- GPUs: {gpu_desc}",
        f"- Torch: {payload['torch']} | CUDA: {payload['cuda']} | Python: {payload['python']}",
        f"- Config: `{payload['config_path']}` — {payload['params']:,} params, global batch {payload['global_batch_size']} × seq {payload['seq_len']} = {payload['global_batch_size'] * payload['seq_len']} tokens/step, precision `{payload['precision']}`",
        f"- Steps per case: {payload['steps']} (first 20% dropped from timing)",
        "",
        "| case | world | TP | PP | DP | backend | ranks/GPU | status | median step ms | tokens/s | TFLOP/s | peak GB | loss first → last | note |",
        "|---|---:|---:|---:|---:|---|---:|---|---:|---:|---:|---:|---|---|",
    ]
    ok = [r for r in payload["runs"] if r.get("status") == "ok"]
    by_case = {r["case"]: r for r in ok}
    baseline = by_case.get("single", {}).get("tokens_per_sec")
    for r in payload["runs"]:
        rpg = "—" if r.get("ranks_per_gpu") is None else str(r["ranks_per_gpu"])
        note = r.get("note", "")
        if r.get("functional_only"):
            note = ("functional only (GPUs oversubscribed); " + note).strip("; ")
        if r.get("status") != "ok":
            lines.append(
                f"| {r['case']} | {r['world']} | {r['tp']} | {r['pp']} | {r['dp']} | {r['backend']} | {rpg} | {r['status']} | — | — | — | — | — | {note} |"
            )
            continue
        tok_s = r["tokens_per_sec"]
        speed = f" ({tok_s / baseline:.2f}× vs single)" if baseline and r["case"] != "single" else ""
        tf = "—" if r.get("tflops_median") is None else f"{r['tflops_median']:.2f}"
        lines.append(
            f"| {r['case']} | {r['world']} | {r['tp']} | {r['pp']} | {r['dp']} | {r['backend']} | {rpg} | ok | "
            f"{r['step_ms_median']:.1f} | {tok_s:,.0f}{speed} | {tf} | {r['peak_mem_gb']:.2f} | "
            f"{r['train_loss_first']} → {r['train_loss_last']} | {note} |"
        )
    lines += [
        "",
        "Notes:",
        "",
        "- TFLOP/s is the trainer's `6 * N * T / step_time` estimate (full model parameter count, not per-rank).",
        "- `peak GB` is `torch.cuda.max_memory_allocated()` on rank 0 of the case (the first pipeline stage for `pp2`).",
        "- Loss values differ slightly between layouts that re-shard initialization (TP/PP) because each rank draws",
        "  its own initial weights; DDP vs FSDP2 share identical initialization and should match closely.",
        "- Cases with more ranks than GPUs (`ranks/GPU > 1`) run the full communication code paths but are not valid",
        "  throughput measurements; they exist to prove the 2D/3D code paths execute on real NCCL hardware.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", default="configs/kaggle/bench_base.yaml")
    parser.add_argument(
        "--cases",
        default=DEFAULT_CASES,
        help=f"Comma list from: {', '.join(CASES)} (or 'default'/'extended')",
    )
    parser.add_argument("--steps", type=int, default=None, help="Override train.max_steps for every case")
    parser.add_argument("--precision", default=None, help="Override train.precision (e.g. fp16 on T4)")
    parser.add_argument("--out-dir", default="runs/kaggle_bench")
    parser.add_argument("--results-json", default="benchmarks/results/kaggle_parallel.json")
    parser.add_argument("--results-md", default="benchmarks/results/kaggle_parallel.md")
    parser.add_argument("--timeout", type=int, default=1200)
    args = parser.parse_args(argv)

    from forgelm.config import Config

    config_path = Path(args.config)
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    cfg = Config.model_validate(raw)
    steps = args.steps or cfg.train.max_steps
    precision = args.precision or cfg.train.precision
    gpus = _gpu_inventory()
    gpu_count = len(gpus)

    cases_arg = args.cases.strip()
    if cases_arg == "default":
        names = [c.strip() for c in DEFAULT_CASES.split(",")]
    elif cases_arg == "extended":
        names = [c.strip() for c in EXTENDED_CASES.split(",")]
    else:
        names = [c.strip() for c in cases_arg.split(",") if c.strip()]
    unknown = [n for n in names if n not in CASES]
    if unknown:
        raise SystemExit(f"Unknown cases: {unknown}; choose from {sorted(CASES)}")

    import torch

    out_dir = Path(args.out_dir)
    logs_dir = out_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[kaggle_bench] GPUs={gpu_count} {[g['name'] for g in gpus]} | config={args.config} | steps={steps} | precision={precision}"
    )
    runs: list[dict[str, Any]] = []
    for name in names:
        case = CASES[name]
        need = case.nproc
        if gpu_count == 0:
            print(f"[kaggle_bench] SKIP {name}: no CUDA GPU visible")
            runs.append(
                {
                    "case": case.name,
                    "world": case.world,
                    "tp": case.tp,
                    "pp": case.pp,
                    "dp": case.dp,
                    "backend": case.backend,
                    "schedule": case.schedule,
                    "nproc": case.nproc,
                    "ranks_per_gpu": None,
                    "functional_only": False,
                    "note": case.note,
                    "status": "skipped (no GPU)",
                    "exit_code": None,
                    "wall_seconds": 0.0,
                    "log": "",
                }
            )
            continue
        if need > gpu_count and case.backend == "fsdp2":
            # FSDP2 would also "work" oversubscribed, but throughput is meaningless; still run for functional proof.
            pass
        print(
            f"[kaggle_bench] running {name}: nproc={case.nproc} tp={case.tp} pp={case.pp} dp={case.dp} backend={case.backend}"
        )
        row = _run_case(
            case,
            config_path=config_path,
            steps=steps,
            out_dir=out_dir,
            logs_dir=logs_dir,
            timeout=args.timeout,
            precision=args.precision,
            gpu_count=gpu_count,
        )
        if row.get("status") == "ok":
            print(
                f"[kaggle_bench] {name}: step {row['step_ms_median']:.1f} ms | {row['tokens_per_sec']:,.0f} tok/s | "
                f"{row['tflops_median']} TFLOP/s | peak {row['peak_mem_gb']:.2f} GB | loss {row['train_loss_first']}→{row['train_loss_last']}"
                + (" | FUNCTIONAL ONLY (ranks > GPUs)" if row["functional_only"] else "")
            )
        else:
            print(f"[kaggle_bench] {name}: {row.get('status')} — see {row.get('log')}")
        runs.append(row)

    payload: dict[str, Any] = {
        "created_at": datetime.now(UTC).isoformat(),
        "config_path": args.config,
        "params": cfg.model.num_parameters(),
        "global_batch_size": cfg.train.global_batch_size,
        "seq_len": cfg.train.seq_len,
        "precision": precision,
        "steps": steps,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "python": sys.version.split()[0],
        "gpus": gpus,
        "runs": runs,
    }
    out_json = Path(args.results_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    out_md = Path(args.results_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(render_markdown(payload), encoding="utf-8")
    print(f"[kaggle_bench] wrote {out_json} and {out_md}")


if __name__ == "__main__":
    main()
