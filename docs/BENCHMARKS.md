# ForgeLM Benchmarks

Every number on this page was produced by code in this repository and is stored in `benchmarks/results/` or `runs/`. Where a number was **not** measured, it is labelled *pending*.

## 0. Test environment

| Component | Value |
|---|---|
| CPU | Intel Core i7-12700H — 14 physical cores / 20 logical threads |
| RAM | 16 GB |
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU, 4 GB, compute capability 8.6, 60 W default power limit (vendor-controlled) |
| OS | Windows 11 (10.0.26300) |
| Python | 3.11.9 |
| PyTorch | 2.16.0+cu132 (CUDA 13.2; `torch.distributed.is_nccl_available() == False` on Windows) |
| Other | transformers 5.27.1, peft 0.22.0, datasets 5.2.0, accelerate 1.16.0, fastapi 0.168.4, pytest 9.2.0, ruff 0.17.8, mypy 2.5.0 |
| Kaggle (§7) | 2× Tesla T4 (14.56 GB, sm_75), PyTorch 2.11.0+cu130, CUDA 13.0, Python 3.13.16 |

### Reproducing

```bash
pytest -q                                                   # 55 tests incl. multi-process gloo + Studio
python benchmarks/bench_cpu_scaling.py --world-sizes 1,2,4 --steps 12
python benchmarks/bench_gpu.py --config configs/tiny_gpu.yaml --warmup 10 --iters 30
python benchmarks/bench_gpu.py --config configs/bench_inference_medium.yaml --skip-train \
  --prompt-len 256 --max-new-tokens 256 --infer-batch-sizes 1,2 \
  --out benchmarks/results/gpu_inference_medium.json --md benchmarks/results/gpu_inference_medium.md
forgelm-train --config configs/tiny_gpu.yaml
forgelm-sft --config configs/sft_smollm2_lora.yaml
python benchmarks/eval_sft.py --config configs/sft_smollm2_lora.yaml --adapter runs/sft_smollm2_lora/best_adapter
```

---

## 1. Test suite

```
$ .venv\Scripts\pytest.exe -q
55 passed, 1 warning in 46.50s
```

Included: config validation/overrides/LR/precision/fingerprint (9), distributed parity tests over `gloo` with real subprocess ranks (3), inference + FastAPI server incl. SSE streaming, stop strings, auth, validation (12), model internals incl. KV-cache equivalence and causal-mask leakage check (11), resume determinism and incompatibility rejection (3), tokenizer/dataset/index sampling (9), and ForgeLM Studio UI/API incl. a tiny training subprocess and benchmark evidence (8). The single warning is a pre-existing `float(loss)` on a grad-tracking tensor in `tests/test_model.py`. `ruff check`, `ruff format --check` and `mypy` (30 source files) are clean.

---

## 2. From-scratch pretraining on the laptop GPU — `runs/tiny_gpu`

Command: `forgelm-train --config configs/tiny_gpu.yaml` (log: `runs/tiny_gpu_train.log`, metrics: `runs/tiny_gpu/metrics.jsonl`, summary: `runs/tiny_gpu/summary.json`).

Model: 11,015,040 parameters — 6 layers, d_model 384, 6 query heads / 2 KV heads (GQA, head_dim 64), SwiGLU d_ff 1024, tied embeddings, vocab 4096, max_seq_len 256. Data: TinyStories (4.58M train / 0.10M val tokens, BPE vocab 4096). Optimiser: AdamW, lr 1e-3 → 1e-4 cosine, 100 warm-up steps, weight decay 0.1, grad clip 1.0. Precision: bf16 autocast. Global batch 16 × seq 256 = 4,096 tokens/step; 6,000 steps.

| Metric | Value |
|---|---|
| Tokens seen | 24,576,000 |
| Wall time | 451.30 s (≈ 54.5k tokens/s average, ~68–80 ms/step) |
| Peak GPU memory | 0.79 GB (`torch.cuda.max_memory_allocated`) |
| Best validation loss | **1.8421** (perplexity 6.31) |
| Final eval | 1.8532 (perplexity 6.38) |
| Parallelism | world=1, tp=1, pp=1, dp=1, DDP backend, bf16 |

Qualitative check (`runs/tiny_gpu/samples.txt`, temperature 0.8, top-k 50, top-p 0.95):

> **Prompt:** Once upon a time
> Once upon a time, there was a little girl named Lily. She loved to play outside, but she didn't know how. Her mommy told her that she couldn't play outside because it was too cold outside. One day, Lily went to the park with her mommy. …

The model is obviously tiny; the point is that the full pipeline (tokenizer → shards → trainer → checkpoints → export → samples) trains a coherent language model from random initialisation on a 4 GB laptop GPU.

---

## 3. LoRA SFT + held-out evaluation — `runs/sft_smollm2_lora`, `benchmarks/results/sft_eval.*`

Command: `forgelm-sft --config configs/sft_smollm2_lora.yaml` then `python benchmarks/eval_sft.py ...` (log: `runs/sft_smollm2_lora.log`).

Setup: `HuggingFaceTB/SmolLM2-135M-Instruct`, LoRA r=16, α=32, dropout 0.05 on `q,k,v,o,gate,up,down` projections (4,884,480 trainable / 139,399,488 total = 3.50%), Dolly-15k chat format with response-only loss, max_seq_len 512, batch 4 × gradient accumulation 4 (effective 16), 200 steps, lr 2e-4 → 2e-5 cosine with 12 warm-up steps, bf16 autocast, grad clip 1.0, best adapter chosen on eval every 50 steps.

| Metric | Value |
|---|---|
| Supervised tokens | 238,377 |
| Training wall time | 709.87 s |
| Final train loss | 1.9680 |
| Best eval loss during training (bf16, 8 batches × 4) | **2.0862** (perplexity 8.05) |
| Peak GPU memory | 3.54 GB (bf16, batch 4, seq 512) |
| Held-out re-eval (fp32, 32 examples), base | 2.2619 (perplexity 9.60) |
| Held-out re-eval (fp32, 32 examples), + adapter | **2.0847** (perplexity 8.04) |
| Δ loss (adapter − base) | **−0.1773** |

The trainer's best eval (2.0862 under bf16 autocast) and the fp32 re-evaluation (2.0847) agree within 0.0015, which is the intended sanity check. The eval split is 100 examples randomly held out from the first 3,100 Dolly-15k `train` rows (seed 42); the score covers 32 of them (Dolly-15k has no test split). This is a small-sample sanity signal, not a benchmark claim.

Before/after examples (`runs/sft_smollm2_lora/samples.txt`, greedy):

| Prompt | Base | + LoRA adapter |
|---|---|---|
| "Give me two tips for staying focused while studying." | long fluent answer about study schedules and Pomodoro | "1. Use a planner or calendar to keep track of your assignments and deadlines. 2. Take regular breaks to avoid burnout and maintain focus." |
| "Turn the sentence into a polite request: Send me the report." | "Please send me the report." | "I would like to send you the report." |

---

## 4. CPU data-parallel scaling with real `torchrun` workers — `benchmarks/results/cpu_ddp_scaling.*`

Command: `python benchmarks/bench_cpu_scaling.py --world-sizes 1,2,4 --steps 12` (logs: `runs/bench_cpu_ddp/logs/world_{1,2,4}.log`, run dirs `runs/bench_cpu_ddp/world_{1,2,4}`).

Setup: `configs/tiny_cpu_ddp.yaml` — 1,771,200 params (4 layers, d_model 192, 6/2 heads, SwiGLU 512, tied embeddings, vocab 1024), fp32, gloo, global batch 16 × seq 128 = 2,048 tokens/step, 2 warm-up steps dropped, 12 timed steps per world size. `OMP_NUM_THREADS` = 14 / 7 / 3 and gradient accumulation = 4 / 2 / 1 for world = 1 / 2 / 4 so the **global batch is identical** in every row.

| World size | Threads/rank | Grad-accum | Median step ms | Min–max ms | Tokens/s | Speedup | Scaling efficiency | Train loss first → last |
|---:|---:|---:|---:|---|---:|---:|---:|---|
| 1 | 14 | 4 | 1,162.7 | 981.5–1,680.7 | 1,761 | 1.00× | 100.0% | 6.9723 → 6.2156 |
| 2 | 7 | 2 | 887.7 | 706.4–1,704.5 | 2,307 | 1.31× | 65.5% | 6.9651 → 6.2015 |
| 4 | 3 | 1 | 232.3 | 188.9–329.6 | 8,817 | 5.01× | 125.1% | 6.9547 → 6.2241 |

Interpretation:

- DDP over 2 and 4 processes works end-to-end via `torchrun` + gloo, with the same launcher/trainer path that would use NCCL on GPUs, and every row learns (loss drops by ~0.75).
- The 4-process super-linear speedup is **not** a free lunch: at world=1 the tiny model runs 4 sequential microbatches with 14 intra-op threads, which is very inefficient for 192-wide matrices (min–max spread 981–1681 ms). Four ranks with 3 threads each parallelise across microbatches and avoid that overhead. This benchmark validates plumbing and relative throughput on CPU; it is not evidence about GPU scaling.
- Large min–max spreads reflect a shared laptop (other processes running) and OS scheduling. Medians are reported.

---

## 5. Single-GPU training-step sweep — `benchmarks/results/gpu_single_device.{json,md}`

Command: `python benchmarks/bench_gpu.py --config configs/tiny_gpu.yaml --warmup 10 --iters 30 --boost-seconds 2.0`.

Method: 11.0M-param `tiny_gpu` model, seq 256, forward + backward + AdamW step per iteration, median of 30 timed iterations after 10 warm-up iterations, with a 2 s 4096² bf16 matmul burn before each row to wake the boost governor. TFLOP/s is the `6·N·T` estimate (fwd+bwd FLOPs for N parameters and T tokens), useful only for relative comparison. Peak memory is `torch.cuda.max_memory_allocated()` and is deterministic.

Saved table (generated 2026-12-22T16:55Z; `nvidia-smi` at end of run: pstate P0, 1935 MHz, 57.4 W, limit 60 W):

| dtype | micro-batch | seq | tokens/step | step ms | p10–p90 ms | tokens/s | TFLOP/s | peak GB |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| fp32 | 1 | 256 | 256 | 99.4 | 85.0–110.7 | 2,577 | 0.17 | 0.21 |
| fp32 | 4 | 256 | 1,024 | 91.0 | 81.2–101.6 | 11,250 | 0.74 | 0.35 |
| fp32 | 8 | 256 | 2,048 | 85.8 | 75.5–91.3 | 23,874 | 1.58 | 0.56 |
| fp32 | 16 | 256 | 4,096 | 129.4 | 127.8–144.0 | 31,652 | 2.09 | 0.98 |
| fp32 | 32 | 256 | 8,192 | 239.1 | 237.7–239.8 | 34,266 | 2.27 | 1.84 |
| fp32 | 64 | 256 | 16,384 | 679.8 | 667.7–692.2 | 24,102 | 1.59 | 3.55 |
| bf16 | 1 | 256 | 256 | 122.4* | 107.3–144.5 | 2,092 | 0.14 | 0.21 |
| bf16 | 4 | 256 | 1,024 | 117.1* | 102.5–131.8 | 8,745 | 0.58 | 0.31 |
| bf16 | 8 | 256 | 2,048 | 123.2* | 100.9–151.8 | 16,626 | 1.10 | 0.47 |
| bf16 | 16 | 256 | 4,096 | 103.7 | 97.3–115.8 | 39,487 | 2.61 | 0.79 |
| bf16 | 32 | 256 | 8,192 | 119.5 | 115.3–124.9 | 68,545 | 4.53 | 1.41 |
| bf16 | 64 | 256 | 16,384 | 213.1 | 212.3–215.1 | 76,872 | 5.08 | 2.67 |
| fp16 | 1 | 256 | 256 | 112.7* | 104.2–129.8 | 2,272 | 0.15 | 0.21 |
| fp16 | 4 | 256 | 1,024 | 121.1* | 113.0–128.8 | 8,459 | 0.56 | 0.31 |
| fp16 | 8 | 256 | 2,048 | 115.1* | 105.6–126.9 | 17,792 | 1.18 | 0.47 |
| fp16 | 16 | 256 | 4,096 | 119.8 | 104.5–134.8 | 34,199 | 2.26 | 0.79 |
| fp16 | 32 | 256 | 8,192 | 126.3 | 121.8–134.2 | 64,858 | 4.29 | 1.41 |
| fp16 | 64 | 256 | 16,384 | 221.7 | 220.2–225.3 | 73,904 | 4.88 | 2.67 |

**Caveat — laptop GPU power-state volatility.** The RTX 3050 Laptop's power limit is managed by vendor software (OMEN) and flipped between the default 60 W (P0, ~1935 MHz under load) and a 25 W cap (P3–P5, 435–1500 MHz) several times during this session; identical steps become ~3.5–4× slower under the cap. The script records `nvidia-smi` power state in the JSON at the end of the run, but a run can start in one state and end in another. Rows marked `*` (small-batch bf16/fp16) were captured while clocks were still transitioning: in a second run (which later hit the 25 W cap during the fp16 rows) the same bf16 batch 1/4/8 rows measured **41.9 / 40.1 / 40.8 ms** (6,109 / 25,514 / 50,226 tokens/s; 0.40 / 1.69 / 3.32 TFLOP/s). The fp32 rows and all bf16/fp16 rows at batch 16–64 are internally consistent and match the earlier clean run.

Takeaways that are robust to the noise:

- bf16/fp16 tensor cores give **~2.2–3× the tokens/s** of fp32 for the same batch (e.g. batch 32: 34.3k fp32 vs 68.5k bf16), and fit the same batch in ~25–30% less peak memory.
- Throughput peaks at the largest batch that fits: bf16 batch 64 uses 2.67 GB and sustains ~76–77k tokens/s (≈5.1 TFLOP/s estimated) on a 60 W laptop GPU.
- fp32 batch 64 (3.55 GB) exceeds the useful working set and slows down (24.1k tokens/s) — this GPU has only 4 GB and one 11M model step at batch 64 is already near its limit.
- fp16 with dynamic `GradScaler` costs a few percent over bf16 at large batch (221.7 vs 213.1 ms at batch 64) and is the right choice on T4-class GPUs that lack bf16.

### 5.1 KV cache: on vs off

**Tiny 11M model** (`benchmarks/results/gpu_single_device.md`, prompt 32 + 128 new tokens, greedy, GPT with 2 KV heads):

| batch | with cache | without cache | speedup |
|---:|---:|---:|---:|
| 1 | 3.997 s (32 tok/s) | 3.615 s (35 tok/s) | 0.90× |
| 4 | 3.494 s (146 tok/s) | 3.613 s (142 tok/s) | 1.03× |
| 8 | 3.720 s (275 tok/s) | 3.679 s (278 tok/s) | 0.99× |

**Medium 78.7M model** (`configs/bench_inference_medium.yaml`: 12 layers, d_model 768, 12/4 heads, SwiGLU 2048, vocab 4096, max_seq_len 1024, fp32; `benchmarks/results/gpu_inference_medium.{json,md}`; prompt 256 + 256 new tokens, greedy, 3 timed repeats after one warm-up):

| batch | with cache | without cache | speedup |
|---:|---:|---:|---:|
| 1 | 17.711 s (14.5 gen tok/s) | 26.536 s (9.6 gen tok/s) | **1.50×** |
| 2 | 17.770 s (28.8 gen tok/s) | 51.072 s (10.0 gen tok/s) | **2.87×** |

The medium-model run was made while the GPU was power-capped at 25 W (the JSON predates the power-state field), so absolute token rates are heavily pessimistic; both arms ran in the same power state, and the ratio reflects the compute saved by not re-processing the growing prefix each step. Why isn't the tiny model faster with a cache? At prompt 32 the recomputed prefix is so small that per-token wall time is dominated by Python/op-launch overhead; the cached path also does GQA `repeat_interleave`, cache writes and `torch.cat` per token. The cache is an algorithmic win (`O(T²)` → `O(T)` attention per token) that only materialises when the prefix is large enough relative to launch overhead. Batch 2 without cache is ~2× slower than batch 1 (51.1 s vs 26.5 s), while cached decode is flat (17.8 s vs 17.7 s) — exactly the expected signature.

---

## 6. Multi-rank correctness on CPU (`gloo`)

All the following were run locally with `torchrun` on CPU (`CUDA_VISIBLE_DEVICES=''` for the 8-rank job):

| Run directory | Layout | Config | Result |
|---|---|---|---|
| `runs/smoke_ddp2` | DDP=2 | `tiny_cpu_ddp.yaml`, 4 steps | loss 6.9651 → 6.6119, eval 6.5164 |
| `runs/smoke_fsdp2` | FSDP2=2 | 4 steps, DCP checkpoint written | loss 6.9651 → 6.6119, eval 6.5164 (identical to DDP) |
| `runs/smoke_tp2` | TP=2 | 4 steps | loss 6.9660 → 6.6303, eval 6.5467 |
| `runs/smoke_pp2` | PP=2 | 4 steps, 1F1B | loss 6.9365 → 6.7647, eval 6.6951 (an earlier GPipe entry in the same log predates the loss-broadcast fix; the parity test covers both schedules) |
| `runs/smoke_pp2dp2` | PP=2 × DP=2 | 4 ranks, 4 steps | loss 6.9334 → 6.7641, eval 6.6962 |
| `runs/smoke_tp2pp2` | TP=2 × PP=2 | 4 ranks, 4 steps | loss 6.9374 → 6.7708, eval 6.6911 |
| `runs/smoke_3d_tp2_pp2_dp2` | **TP=2 × PP=2 × DP=2** | 8 ranks, 3 steps | train loss **6.9407 → 6.9068 → 6.8595**, eval 6.7646, all 8 ranks finished in ~4.1 s |

The unit tests go further than "it runs": `tests/test_distributed.py` asserts numeric parity against single-process references (see `PARALLELISM.md` §2–4):
- TP=2 logits/loss/gradients match at `atol=1e-5..2e-5`
- PP=2 with GPipe **and** 1F1B matches single-process loss and gradients
- DDP=2 vs FSDP2=2 match train loss, grad norm, eval loss and final exported weights

---

## 7. Kaggle 2× T4 multi-GPU benchmark (NCCL)

The development laptop has one GPU and `torch.distributed.is_nccl_available() == False` on Windows, so multi-GPU runs were executed on Kaggle's free **GPU T4 ×2** session on 2026-12-22. Raw files: `benchmarks/results/kaggle_parallel.{json,md}` (default cases, 40 steps) and `kaggle_parallel_extended.{json,md}` (`pp2_gpipe` plus two oversubscribed cases, 12 steps). Notebook: `notebooks/kaggle/01_2xt4_parallel_benchmark.ipynb`; runbook in [`KAGGLE.md`](KAGGLE.md).

**Environment (from the result JSON, generated 2026-12-22T18:01Z):** 2× Tesla T4, 14.56 GB, sm_75; PyTorch 2.11.0+cu130, CUDA 13.0, Python 3.13.16.

**Model:** `configs/kaggle/bench_base.yaml` — 12,849,664 params (4 layers, d_model 512, 8 query / 4 KV heads, SwiGLU 1408, untied embeddings, vocab 1024), seq 256, micro-batch 4, global batch 16 (4,096 tokens/step), fp16, AdamW lr 6e-4. 40 steps per case, first 20% (8 steps) dropped from timing → 32 timed steps; `pp2_gpipe` and the oversubscribed cases used 12 steps (10 timed for `pp2_gpipe`).

| case | ranks | TP | PP | DP | backend | schedule | status | step ms median (min–max) | tokens/s | vs single | TFLOP/s (est.) | peak GB | loss first → last |
|---|---:|---:|---:|---:|---|---|---|---:|---:|---:|---:|---:|---|
| `single` | 1 | 1 | 1 | 1 | ddp | — | ok | 63.58 (59.47–77.11) | 64,425 | 1.00× | 5.37 | 0.349 | 6.9478 → 5.4122 |
| `ddp2` | 2 | 1 | 1 | 2 | ddp | — | ok | 45.75 (44.94–53.11) | 89,524 | 1.39× | 7.47 | 0.397 | 6.947 → 5.4066 |
| `fsdp2` | 2 | 1 | 1 | 2 | fsdp2 | — | ok | 92.59 (87.16–111.87) | 44,238 | 0.69× | 3.69 | 0.246 | 6.947 → 5.4085 |
| `tp2` | 2 | 2 | 1 | 1 | ddp | — | ok | 109.23 (106.24–142.78) | 37,499 | 0.58× | 3.13 | 0.212 | 6.9447 → 5.4519 |
| `pp2` | 2 | 1 | 2 | 1 | ddp | 1F1B | ok | 38.85 (36.54–63.33) | 105,418 | 1.64× | 8.79 | 0.223 | 6.9452 → 5.3292 |
| `pp2_gpipe` | 2 | 1 | 2 | 1 | ddp | GPipe | ok (12 steps) | 40.02 (37.99–44.96) | 102,358 | 1.59× | 8.54 | 0.284 | 6.9452 → 5.8533 |
| `tp2pp2` | 4 | 2 | 2 | 1 | ddp | 1F1B | **failed (exit 1)** | — | — | — | — | — | — |
| `tp2pp2dp2` | 8 | 2 | 2 | 2 | ddp | 1F1B | **failed (exit 1)** | — | — | — | — | — | — |

Notes:

- `tokens/s = 4,096 / step_ms`; `vs single` normalises to `single` tokens/s; `TFLOP/s` is the trainer's `flops_per_token` estimator (6·N plus the causal-attention term) over the full parameter count, not per rank. `peak GB` is `torch.cuda.max_memory_allocated()` on rank 0 (stage 0 for `pp2`).
- `ddp2` and `fsdp2` share initialization, so their losses agree closely (5.4066 vs 5.4085); TP/PP re-shard initialization so their trajectories differ slightly. Cross-layout correctness is covered by the gloo parity tests in §6, not by comparing losses here.
- `pp2` uses 40 steps and `pp2_gpipe` 12 steps, so loss-first/last spans differ; compare the steady-state medians (1F1B 38.85 ms vs GPipe 40.02 ms, ~3% faster) and peak memory (0.223 vs 0.284 GB).

### 7.1 What the numbers show

- **Pipeline parallelism wins at this size: `pp2` 1.64× (1F1B) and `pp2_gpipe` 1.59× (GPipe) over one GPU.** With `P=2` stages and `M=4` microbatches the ideal bubble is `(P−1)/(M+P−1)=20%`, so the ideal speedup is `2×0.8=1.6×`; 1.64× lands on that model. Each stage holds half the layers and the two micro-batch streams overlap; 1F1B beats GPipe by ~3% at lower activation memory.
- **Data parallel `ddp2` reaches 1.39× (69.5% efficiency)**, well short of 2×. At 12.9M params the fp16 gradient all-reduce is ~26 MB per step over PCIe and the step is only 45.8 ms; the pre-run guess of 1.6–1.9× was optimistic.
- **FSDP2=2 is slower than DDP (0.69× vs single; 2.0× slower than DDP) but uses 38% less peak memory (0.246 vs 0.397 GB).** Per-block all-gather/reduce-scatter overhead dominates when parameters are this small; the trade is memory for communication, and it only pays when weights don't fit.
- **TP=2 is 0.58×** — collective-latency bound. Per-layer all-reduces cannot be hidden by 12.9M-param compute even across two T4s in one host; TP is for large hidden dimensions and NVLink-connected ranks, matching the design notes in `PARALLELISM.md`.
- **Oversubscribed 2D/3D cases did not complete on the 2-GPU node.** `tp2pp2` (4 ranks, 2/GPU) and `tp2pp2dp2` (8 ranks, 4/GPU) exited 1; their status is preserved verbatim in `kaggle_parallel_extended.*` (case logs are in `runs/kaggle_bench/logs/` on Kaggle, not committed). No NCCL throughput or NCCL-functional claim is made for 2D/3D; the 8-process CPU/`gloo` smoke in §6 remains the 3D functional proof. Real 2D/3D throughput needs ≥4 / ≥8 GPUs.

### 7.2 Megatron-Core 0.21.0 comparison (measured, same 2× T4 session)

`notebooks/kaggle/02_megatron_core_comparison.ipynb` ran `benchmarks/bench_megatron_core.py` on 2026-12-22 in the same Kaggle **GPU T4 ×2** environment as §7, with `megatron-core==0.21.0`, `GPTModel`, `get_gpt_layer_local_spec()`, `initialize_model_parallel` and `get_forward_backward_func()`. Model shape, batch size, fp16 precision, AdamW lr 6e-4, gradient clip 1.0, static loss scale ×256 and 40 steps (32 timed) match `configs/kaggle/bench_base.yaml`. Raw files: `benchmarks/results/megatron_core/{single,ddp2,tp2,pp2}.json`; all four have `status: ok`, `master_weights: true` and `loss_finite: true`.

| case | ranks | layout | ForgeLM step ms | MC step ms median (min–p90) | ForgeLM tok/s | MC tok/s | MC vs single | ForgeLM vs single | ForgeLM peak GB | MC peak GB |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `single` | 1 | 1×1×1 | 63.58 | 92.56 (90.38–95.37) | 64,425 | 44,253 | 1.00× | 1.00× | 0.349 | 0.391 |
| `ddp2` | 2 | 1×1×2 | 45.75 | 58.02 (56.58–60.35) | 89,524 | 70,598 | **1.60×** | 1.39× | 0.397 | 0.416 |
| `tp2` | 2 | 2×1×1 | 109.23 | 106.69 (102.69–110.57) | 37,499 | 38,393 | 0.87× | 0.58× | 0.212 | 0.232 |
| `pp2` | 2 | 1×2×1 | 38.85 | 67.98 (64.97–72.96) | 105,418 | 60,249 | 1.36× | 1.64× | 0.223 | 0.288 |

Notes and caveats:

- **Not a pure kernel apples-to-apples comparison.** The local spec uses plain PyTorch layers with eager `DotProductAttention` (explicit bmm + softmax), while ForgeLM uses `F.scaled_dot_product_attention`; no Transformer Engine or fused softmax is enabled on either side. On a 12.9M-parameter model that kernel difference is a large part of the single-step time. Compare the scaling curves and peak memory, and treat Megatron-Core with Transformer Engine / fused kernels as the production-speed path.
- **Different training data.** The ForgeLM benchmark trains on TinyShakespeare (`loss 6.9478 → 5.4122`), while `bench_megatron_core.py` generates uniform random tokens from vocab 1024 (`loss ≈ ln(1024) = 6.931`; `6.9869 → 6.9531`). Loss values are therefore not comparable across the two stacks; `loss_finite: true` only confirms the fp32-master-weight fp16 path stayed finite and decreasing.
- **TFLOP/s is not directly comparable.** ForgeLM's `tflops_median` uses the trainer's `flops_per_token` (6·N plus the causal-attention term, ~1.08× plain 6NT); the MC JSON's `tflops_est` uses plain `6·N·tokens`. MC's `tflops_est` values for reference are 3.41 / 5.44 / 2.96 / 4.65 (`single`/`ddp2`/`tp2`/`pp2`).
- MC covers only these four cases: no `fsdp2` and no `pp2_gpipe` row. MC `pp2` is Megatron's default non-interleaved 1F1B schedule; ForgeLM `pp2` is also 1F1B.
- One 2× T4 session, 12.9M params, fp16, PCIe, 40 steps; do not generalise to larger models, more GPUs or NVLink.

What the comparison shows:

- **Megatron-Core is slower per step on `single` (92.56 vs 63.58 ms, 1.46×), `ddp2` (58.02 vs 45.75 ms, 1.27×) and `pp2` (67.98 vs 38.85 ms, 1.75×), and slightly faster only on `tp2` (106.69 vs 109.23 ms, 0.98×).** With the eager local-spec attention kernel this is not a statement that Megatron-Core is slower in production; it is the measured result for this plain-PyTorch configuration.
- **MC `ddp2` scales better than ForgeLM (1.60× vs 1.39×)**, though both still fall short of 2× at this model size. Both scripts wrap the model in PyTorch `DistributedDataParallel` with `gradient_as_bucket_view=True`; the surrounding model/loss/optimizer plumbing differs, so this run does not isolate one cause for the gap.
- **ForgeLM `pp2` scales better than MC `pp2` (1.64× vs 1.36×)** in this run: ForgeLM's 1F1B lands on the 1.6× ideal for a 20% bubble at `P=2, M=4`, while MC's default non-interleaved 1F1B with local-spec kernels lands at 1.36× at 4 layers / 4 microbatches.
- **MC peak memory is higher in every case** (`single` 0.391 vs 0.349 GB, `ddp2` 0.416 vs 0.397, `tp2` 0.232 vs 0.212, `pp2` 0.288 vs 0.223).

---

## 8. What the results do and do not show

| Claim | Supported by |
|---|---|
| GPT training from scratch works end-to-end on a 4 GB laptop GPU | §2 (loss 1.8421, coherent samples, 451 s) |
| Tensor/pipeline/data parallelism are mathematically correct | §6 tests (TP/PP grads & logits vs single process; DDP vs FSDP2 weights) |
| 3D TP×PP×DP composes and trains | §6 8-rank smoke, loss 6.9407 → 6.8595 |
| Real multi-process DDP launches and trains via `torchrun` | §4 gloo scaling (world 1/2/4) |
| Parameter-efficient fine-tuning + held-out evaluation works | §3 LoRA SFT (2.2619 → 2.0847) |
| KV cache gives large speedups when the context is long enough | §5.1 medium model (1.50× at batch 1, 2.87× at batch 2), and a documented null result for tiny context |
| Inference server behaves like an OpenAI-style completions API | 12 server tests in `tests/test_inference_serve.py` |
| Multi-GPU NCCL training and parallelism layouts on 2× T4 | §7 (`ddp2` 1.39×, `pp2` 1.64×, `pp2_gpipe` 1.59×, `fsdp2` 0.69× at −38% peak memory, `tp2` 0.58×); raw files `benchmarks/results/kaggle_parallel*` |
| 2D/3D TP×PP×DP throughput on NCCL GPUs | **Not yet** — oversubscribed 4/8-rank cases exited 1 on the 2-GPU Kaggle node (§7.1); 3D is proven functionally on 8 CPU/`gloo` processes (§6) |
| Megatron-Core 0.21.0 comparison | §7.2 (measured, local spec): MC `ddp2` scales 1.60× vs ForgeLM 1.39×; MC `pp2` 1.36× vs ForgeLM 1.64×; MC `tp2` 0.87× vs ForgeLM 0.58×; MC slower per step on `single`/`ddp2`/`pp2` with eager attention; raw files `benchmarks/results/megatron_core/*.json` |
| Docker image builds/runs | **Not verified** — Docker daemon unavailable on the dev laptop |
| CI workflow passes on GitHub-hosted runners | **Verified** — GitHub Actions `ci` run 1 on commit `eb00ba8`, conclusion: success |
