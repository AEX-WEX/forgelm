"""Single-device training + inference benchmark for a ForgeLM GPT model.

Measures, on one GPU (or CPU):

* **Training step** (forward + backward + AdamW step, autocast for bf16/fp16)
  across dtypes and micro-batch sizes: median step time, tokens/s, achieved
  TFLOP/s (``6 * N * T`` approximation) and peak allocated GPU memory.
* **Decoding** with and without the KV cache: wall-clock and tokens/s for a
  fixed prompt and generation length.

Everything is reproducible from a YAML config; results are written as JSON and
a Markdown table::

    python benchmarks/bench_gpu.py --config configs/tiny_gpu.yaml
    python benchmarks/bench_gpu.py --config configs/tiny_gpu.yaml --dtypes bf16,fp16 --batch-sizes 8,16,32

Numbers in ``benchmarks/results/`` quoted in the docs come from this script.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import platform
import statistics
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
import yaml

from forgelm.config import ModelConfig
from forgelm.inference.generate import generate
from forgelm.models.transformer import GPTModel
from forgelm.utils import count_parameters, set_seed


def _resolve_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but not available")
    return torch.device(name)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _warm_gpu(device: torch.device, seconds: float = 2.0) -> None:
    """Saturate the GPU with large matmuls so dynamic clocks ramp to their boost state.

    Laptop GPUs run light kernels (like a 11M-parameter step on this laptop) at a low
    P-state - observed 435 MHz instead of ~1930 MHz, a ~4x slowdown - until a heavy
    tensor-core workload wakes the boost governor. We therefore run a short 4096x4096
    matmul burn immediately before every timed row; the burn itself is not measured.
    """

    if device.type != "cuda" or seconds <= 0:
        return
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    a = torch.randn(4096, 4096, device=device, dtype=dtype)
    b = torch.randn(4096, 4096, device=device, dtype=dtype)
    deadline = time.perf_counter() + seconds
    while time.perf_counter() < deadline:
        for _ in range(8):
            a = a @ b
        _sync(device)
    del a, b
    torch.cuda.empty_cache()


def _gpu_power_state(device: torch.device) -> dict[str, Any] | None:
    """Capture `nvidia-smi` power/clock state so a throttled laptop run is visible in the JSON.

    Laptop GPUs can be capped below their default power limit by vendor software (observed:
    ``Current Power Limit: 25 W`` instead of 60 W, P3/400-600 MHz instead of P0/~1900 MHz),
    which changes absolute timings by ~3-4x. The metadata lets readers judge the row.
    """

    if device.type != "cuda":
        return None
    import re
    import subprocess

    index = device.index if device.index is not None else torch.cuda.current_device()
    state: dict[str, Any] = {"index": index}
    try:
        query = subprocess.run(
            [
                "nvidia-smi",
                "-i",
                str(index),
                "--query-gpu=pstate,clocks.sm,power.draw",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if query.returncode == 0 and query.stdout.strip():
            parts = [p.strip() for p in query.stdout.strip().splitlines()[0].split(",")]
            if len(parts) == 3:
                state["pstate"] = parts[0]
                state["sm_clock_mhz"] = _to_number(parts[1])
                state["power_draw_w"] = _to_number(parts[2])
        detail = subprocess.run(
            ["nvidia-smi", "-i", str(index), "-q", "-d", "POWER"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        for key, label in (
            ("power_limit_w", "Current Power Limit"),
            ("default_power_limit_w", "Default Power Limit"),
        ):
            match = re.search(rf"{label}\s*:\s*([0-9.]+)", detail.stdout)
            if match:
                state[key] = float(match.group(1))
    except (OSError, subprocess.SubprocessError):
        state["error"] = "nvidia-smi unavailable"
    return state


def _to_number(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:
        return None


def _load_model_config(path: Path) -> tuple[ModelConfig, dict[str, Any]]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return ModelConfig.model_validate(raw["model"]), raw


def _dtype_spec(name: str, device: torch.device) -> tuple[torch.dtype, bool] | None:
    """Return ``(compute dtype, use GradScaler)`` or ``None`` if unsupported."""

    if name == "fp32":
        return torch.float32, False
    if device.type != "cuda":
        return None
    if name == "bf16":
        return (torch.bfloat16, False) if torch.cuda.is_bf16_supported() else None
    if name == "fp16":
        return torch.float16, True
    raise ValueError(f"Unknown dtype {name!r}")


def _autocast(device: torch.device, dtype: torch.dtype) -> Any:
    if device.type == "cuda" and dtype != torch.float32:
        return torch.autocast(device_type="cuda", dtype=dtype)
    return contextlib.nullcontext()


def _make_batch(
    vocab_size: int, batch: int, seq_len: int, device: torch.device, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    x = torch.randint(0, vocab_size, (batch, seq_len), generator=gen).to(device)
    y = torch.randint(0, vocab_size, (batch, seq_len), generator=gen).to(device)
    return x, y


def bench_train(
    model: GPTModel,
    *,
    vocab_size: int,
    batch_size: int,
    seq_len: int,
    dtype_name: str,
    device: torch.device,
    warmup: int,
    iters: int,
    params: int,
) -> dict[str, Any]:
    """Time ``warmup + iters`` full training steps and return the summary row."""

    spec = _dtype_spec(dtype_name, device)
    assert spec is not None
    compute_dtype, use_scaler = spec
    model.train()
    model.zero_grad(set_to_none=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.95), weight_decay=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    x, y = _make_batch(vocab_size, batch_size, seq_len, device)

    def one_step() -> None:
        optimizer.zero_grad(set_to_none=True)
        with _autocast(device, compute_dtype):
            out = model(x, labels=y, return_logits=False)
            assert out.loss is not None
            loss = out.loss
        if use_scaler:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.empty_cache()
    for _ in range(warmup):
        one_step()
    _sync(device)

    times_ms: list[float] = []
    for _ in range(iters):
        start = time.perf_counter()
        one_step()
        _sync(device)
        times_ms.append((time.perf_counter() - start) * 1000.0)

    median_ms = statistics.median(times_ms)
    sorted_ms = sorted(times_ms)
    p10 = sorted_ms[max(0, int(0.1 * (len(sorted_ms) - 1)))]
    p90 = sorted_ms[min(len(sorted_ms) - 1, int(0.9 * (len(sorted_ms) - 1)))]
    tokens = batch_size * seq_len
    tokens_per_sec = tokens / (median_ms / 1000.0)
    tflops = 6.0 * params * tokens / (median_ms / 1000.0) / 1e12

    row: dict[str, Any] = {
        "dtype": dtype_name,
        "batch_size": batch_size,
        "seq_len": seq_len,
        "tokens_per_step": tokens,
        "step_ms_median": round(median_ms, 3),
        "step_ms_p10": round(p10, 3),
        "step_ms_p90": round(p90, 3),
        "tokens_per_sec": round(tokens_per_sec, 1),
        "tflops_est": round(tflops, 3),
        "peak_mem_gb": round(torch.cuda.max_memory_allocated(device) / 2**30, 3)
        if device.type == "cuda"
        else None,
        "status": "ok",
    }
    model.zero_grad(set_to_none=True)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return row


@torch.no_grad()
def bench_inference(
    model: GPTModel,
    *,
    batch_size: int,
    prompt_len: int,
    max_new_tokens: int,
    device: torch.device,
    repeats: int = 3,
) -> dict[str, Any]:
    """Compare greedy decoding with and without the KV cache."""

    model.eval()
    prompt = torch.randint(0, model.config.vocab_size, (batch_size, prompt_len), device=device)
    rows: dict[str, Any] = {
        "batch_size": batch_size,
        "prompt_len": prompt_len,
        "max_new_tokens": max_new_tokens,
    }
    for use_cache in (True, False):
        key = "with_kv_cache" if use_cache else "without_kv_cache"
        # one warm-up call
        generate(model, prompt, max_new_tokens=max_new_tokens, temperature=0.0, use_cache=use_cache)
        _sync(device)
        times: list[float] = []
        for _ in range(repeats):
            start = time.perf_counter()
            out = generate(model, prompt, max_new_tokens=max_new_tokens, temperature=0.0, use_cache=use_cache)
            _sync(device)
            times.append(time.perf_counter() - start)
            assert out.shape[1] == prompt_len + max_new_tokens
        median_s = statistics.median(times)
        generated = batch_size * max_new_tokens
        rows[key] = {
            "seconds_median": round(median_s, 4),
            "generated_tokens_per_sec": round(generated / median_s, 1),
            "total_tokens_per_sec": round(batch_size * (prompt_len + max_new_tokens) / median_s, 1),
        }
    rows["speedup"] = round(
        rows["without_kv_cache"]["seconds_median"] / rows["with_kv_cache"]["seconds_median"], 2
    )
    return rows


def render_markdown(payload: dict[str, Any]) -> str:
    hw = payload["device"]
    lines = [
        "# Single-device benchmark",
        "",
        f"- Generated: {payload['created_at']}",
        f"- Device: {hw['name']} ({hw['type']}; capability {hw.get('capability')})",
        f"- Torch: {payload['torch']} | CUDA: {payload['cuda']} | Python: {payload['python']} | OS: {payload['platform']}",
        f"- Model: `{payload['config_path']}` — {payload['params']:,} parameters",
    ]
    power = payload.get("gpu_power_state")
    if power:
        bits = []
        if power.get("pstate"):
            bits.append(f"pstate {power['pstate']}")
        if power.get("sm_clock_mhz") is not None:
            bits.append(f"SM clock {power['sm_clock_mhz']:.0f} MHz")
        if power.get("power_draw_w") is not None:
            bits.append(f"draw {power['power_draw_w']:.1f} W")
        if power.get("power_limit_w") is not None:
            limit = f"{power['power_limit_w']:.0f} W"
            if power.get("default_power_limit_w") is not None:
                limit += f" (default {power['default_power_limit_w']:.0f} W)"
            bits.append(f"power limit {limit}")
        if bits:
            lines.append(f"- GPU power state at end of run: {', '.join(bits)}")
    lines += [
        "",
        "## Training step (fwd + bwd + AdamW, median of timed iterations)",
        "",
        "| dtype | micro-batch | seq | tokens/step | step ms (median) | p10–p90 ms | tokens/s | TFLOP/s (est) | peak GB | status |",
        "|---|---:|---:|---:|---:|---|---:|---:|---:|---|",
    ]
    for r in payload["train"]:
        if r["status"] != "ok":
            lines.append(
                f"| {r['dtype']} | {r['batch_size']} | {r['seq_len']} | {r['tokens_per_step']} | — | — | — | — | — | {r['status']} |"
            )
            continue
        mem = "—" if r["peak_mem_gb"] is None else f"{r['peak_mem_gb']:.2f}"
        lines.append(
            f"| {r['dtype']} | {r['batch_size']} | {r['seq_len']} | {r['tokens_per_step']} | {r['step_ms_median']:.1f} | "
            f"{r['step_ms_p10']:.1f}–{r['step_ms_p90']:.1f} | {r['tokens_per_sec']:,.0f} | {r['tflops_est']:.2f} | {mem} | ok |"
        )
    inf = payload.get("inference") or []
    if inf:
        lines += [
            "",
            "## Greedy decoding: KV cache on vs off",
            "",
            "| batch | prompt | new tokens | with cache: s | with cache: tok/s | no cache: s | no cache: tok/s | speedup |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in inf:
            c, n = r["with_kv_cache"], r["without_kv_cache"]
            lines.append(
                f"| {r['batch_size']} | {r['prompt_len']} | {r['max_new_tokens']} | {c['seconds_median']:.3f} | "
                f"{c['generated_tokens_per_sec']:,.0f} | {n['seconds_median']:.3f} | {n['generated_tokens_per_sec']:,.0f} | {r['speedup']:.2f}x |"
            )
    lines += [
        "",
        "TFLOP/s is the standard `6 * N * T` estimate (fwd+bwd FLOPs for `N` parameters and `T` tokens); it",
        "includes embedding/optimizer overhead only approximately and is meant for relative comparison.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", default="configs/tiny_gpu.yaml")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--dtypes", default="fp32,bf16,fp16")
    parser.add_argument("--batch-sizes", default="1,4,8,16,32,64")
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--skip-inference", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument(
        "--boost-seconds",
        type=float,
        default=2.0,
        help="Seconds of heavy matmul burn before each timed row to ramp GPU clocks (0 disables)",
    )
    parser.add_argument("--infer-batch-sizes", default="1,4,8")
    parser.add_argument("--prompt-len", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--out", default="benchmarks/results/gpu_single_device.json")
    parser.add_argument("--md", default="benchmarks/results/gpu_single_device.md")
    args = parser.parse_args(argv)

    device = _resolve_device(args.device)
    model_cfg, raw = _load_model_config(Path(args.config))
    seq_len = args.seq_len or int(raw.get("train", {}).get("seq_len", 256))
    seq_len = min(seq_len, model_cfg.max_seq_len)
    dtypes = [d.strip() for d in args.dtypes.split(",") if d.strip()]
    batch_sizes = [int(b) for b in args.batch_sizes.split(",") if b.strip()]

    set_seed(0)
    model = GPTModel(model_cfg).to(device)
    params = count_parameters(model)
    print(f"[bench_gpu] device={device} model={args.config} params={params:,} seq_len={seq_len}")

    # Decoding first: the GPU is idle/cool, so launch-latency-bound measurements
    # are not distorted by a preceding sustained training sweep.
    inference_rows: list[dict[str, Any]] = []
    if not args.skip_inference:
        for batch_size in [int(b) for b in args.infer_batch_sizes.split(",") if b.strip()]:
            if args.prompt_len + args.max_new_tokens > model_cfg.max_seq_len:
                print("[bench_gpu] skipping inference: prompt + max_new_tokens exceeds max_seq_len")
                break
            _warm_gpu(device, seconds=args.boost_seconds)
            row = bench_inference(
                model,
                batch_size=batch_size,
                prompt_len=args.prompt_len,
                max_new_tokens=args.max_new_tokens,
                device=device,
            )
            print(
                f"[bench_gpu] infer batch={batch_size} with_cache={row['with_kv_cache']['generated_tokens_per_sec']:,.0f} tok/s "
                f"no_cache={row['without_kv_cache']['generated_tokens_per_sec']:,.0f} tok/s speedup={row['speedup']}x"
            )
            inference_rows.append(row)

    train_rows: list[dict[str, Any]] = []
    if not args.skip_train:
        for dtype_name in dtypes:
            if _dtype_spec(dtype_name, device) is None:
                print(f"[bench_gpu] skipping dtype={dtype_name} (unsupported on {device.type})")
                continue
            for batch_size in batch_sizes:
                _warm_gpu(device, seconds=args.boost_seconds)
                try:
                    row = bench_train(
                        model,
                        vocab_size=model_cfg.vocab_size,
                        batch_size=batch_size,
                        seq_len=seq_len,
                        dtype_name=dtype_name,
                        device=device,
                        warmup=args.warmup,
                        iters=args.iters,
                        params=params,
                    )
                except torch.OutOfMemoryError:
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    row = {
                        "dtype": dtype_name,
                        "batch_size": batch_size,
                        "seq_len": seq_len,
                        "tokens_per_step": batch_size * seq_len,
                        "status": "oom",
                    }
                print(
                    f"[bench_gpu] train dtype={dtype_name:4s} batch={batch_size:3d} "
                    + (
                        f"step={row['step_ms_median']:.1f}ms tok/s={row['tokens_per_sec']:,.0f} "
                        f"tflops={row['tflops_est']:.2f} peak={row['peak_mem_gb']}GB"
                        if row["status"] == "ok"
                        else f"status={row['status']}"
                    )
                )
                train_rows.append(row)

    payload: dict[str, Any] = {
        "created_at": datetime.now(UTC).isoformat(),
        "config_path": args.config,
        "params": params,
        "model_config": model_cfg.model_dump(mode="json"),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "device": {
            "type": device.type,
            "name": torch.cuda.get_device_name(device)
            if device.type == "cuda"
            else platform.processor() or "cpu",
            "capability": ".".join(str(v) for v in torch.cuda.get_device_capability(device))
            if device.type == "cuda"
            else None,
            "count": torch.cuda.device_count() if device.type == "cuda" else 0,
        },
        "gpu_power_state": _gpu_power_state(device),
        "train": train_rows,
        "inference": inference_rows,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md_path = Path(args.md)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(render_markdown(payload), encoding="utf-8")
    print(f"[bench_gpu] wrote {out_path} and {md_path}")


if __name__ == "__main__":
    main()
