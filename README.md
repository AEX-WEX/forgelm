# ForgeLM

**A production-grade distributed LLM training stack in pure PyTorch** — Megatron-style tensor, pipeline and data parallelism written from scratch, plus from-scratch pretraining, LoRA fine-tuning, held-out evaluation and an OpenAI-compatible inference server.

ForgeLM is a learning + portfolio project for Senior LLM Engineer roles: every parallelism mechanism is implemented and unit-tested against a single-process reference rather than hidden behind a framework, benchmarked over NCCL on 2× T4, and compared on the same GPT shape against NVIDIA's Megatron-Core 0.21.0 (measured; plain-PyTorch local spec, kernel caveat noted below).

```
                      ┌────────────────────────────────────────────────────────────┐
                      │                     forgelm-train                         │
                      │  pydantic config → token shards → GPTModel → Trainer      │
                      └───────┬──────────────────┬──────────────────┬────────────┘
                              │                  │                  │
              ┌───────────────▼──────┐  ┌────────▼────────┐  ┌──────▼──────────────┐
              │  Tensor parallel     │  │ Pipeline parallel│  │ Data parallel       │
              │  Column/RowParallel  │  │ GPipe | 1F1B     │  │ DDP | FSDP2         │
              │  VocabParallelEmbed  │  │ async isend/irecv│  │ (or manual all-     │
              │  fwd all-reduce,     │  │ loss broadcast,  │  │  reduce when PP>1)  │
              │  bwd all-reduce      │  │ static fp16 loss │  │                     │
              │                      │  │ scaling          │  │                     │
              └──────────┬───────────┘  └────────┬─────────┘  └──────┬──────────────┘
                         └─────────────── rank = dp·(pp·tp) + pp·tp + tp ─────────────┘
                              │
                consolidated model.pt (TP/PP gathered) or DCP shards (FSDP2)
                              │
        ┌─────────────────────┼───────────────────────┬──────────────────────┐
        ▼                     ▼                       ▼                      ▼
  forgelm-generate      forgelm-serve           forgelm-sft            benchmarks/
  KV-cached decoding    FastAPI /v1/completions  LoRA SFT + eval        GPU sweep, CPU DDP
  (CLI)                 SSE streaming, /metrics  (transformers + peft)  scaling, Kaggle 2×T4
```

## What is implemented

| Area | What is in the repo |
|---|---|
| **GPT model** (`forgelm/models`) | Pre-norm decoder-only transformer: RMSNorm, RoPE (split-half), SwiGLU MLP, grouped-query attention (GQA), tied or untied embeddings, KV cache, gradient checkpointing, `ignore_index` loss masking. |
| **Tensor parallelism** (`parallel/layers.py`) | `ColumnParallelLinear`, `RowParallelLinear`, `VocabParallelEmbedding` (vocab padded to a multiple of `tp_size` and trimmed on export), copy/reduce autograd regions that keep forward all-reduce out of the graph and all-reduce in backward. |
| **Pipeline parallelism** (`parallel/pipeline.py`) | `GPipeSchedule` and `OneForwardOneBackwardSchedule` (1F1B) with explicit backward, asynchronous `dist.isend`/`irecv` between stages, per-microbatch gradient accumulation, loss broadcast from the last stage to the whole pipeline group and static loss scaling for fp16. |
| **Data parallelism** (`parallel/data_parallel.py`) | PyTorch DDP with gradient accumulation via `no_sync`, FSDP2 (`fully_shard`) with mixed precision / CPU offload options, DTensor-aware gradient norm clipping, and manual gradient all-reduce when pipeline parallelism is active. |
| **Checkpointing** (`training/checkpoint.py`) | Consolidated `model.pt` gathered from TP/PP shards (with per-parameter shard specs), per-rank optimizer shards, resume with model+optimizer+RNG state and config fingerprint validation, DCP for FSDP2, and a standalone inference export (`config.json`, `model.pt`, `tokenizer.json`). |
| **Data** (`data/`) | Byte-level BPE tokenizer trained from scratch, memory-mapped `uint16`/`uint32` token shards, deterministic sampling and validation indices that are disjoint across DP ranks. |
| **SFT** (`sft/train_sft.py`) | Explicit LoRA fine-tuning loop (transformers + peft): response-only loss masking, gradient accumulation, cosine LR with warm-up, bf16/fp16/fp32 auto precision, best-adapter selection on a held-out split, before/after generations, adapter + merged fp32 export. |
| **Inference & serving** (`inference/`, `serve/`) | KV-cached sampling (temperature, top-k, top-p, seed), SSE streaming, FastAPI server with `/v1/completions`, `/v1/models`, `/healthz`, Prometheus-style `/metrics`, optional bearer auth and request validation, plus **ForgeLM Studio** — a local browser UI (`forgelm-serve --studio`) for checkpoint selection, streaming prompts, config validation, live training and benchmark inspection. |
| **Engineering** | 55 tests (config, tokenizer, model, resume, inference/server, Studio UI, and **multi-process gloo tests** for TP, PP, DDP and FSDP2 parity), `ruff`, `mypy` clean, pre-commit, CI workflow, Dockerfile. |

## Measured results (local machine)

Everything in this section was **actually run** on the development laptop: Intel Core i7-12700H (14 cores / 20 threads, 16 GB RAM), NVIDIA RTX 3050 Laptop GPU (4 GB, sm_86), Windows 11, PyTorch 2.16.0+cu132, Python 3.11.9. Numbers are copied from the JSON/Markdown files in `benchmarks/results/` and `runs/`.

### 1. From-scratch pretraining on the GPU (`runs/tiny_gpu`)

`forgelm-train --config configs/tiny_gpu.yaml` — 11.0M-parameter GPT (6 layers, d_model 384, 6 query / 2 KV heads, SwiGLU 1024, tied embeddings, vocab 4096), trained from random init on TinyStories.

| Metric | Value |
|---|---|
| Steps / tokens | 6,000 steps × 16 × 256 = **24.58M tokens** |
| Wall time | **451.3 s** (0.79 GB peak GPU memory, bf16) |
| Throughput | ~54.5k tokens/s average (~68–80 ms/step) |
| Best validation loss | **1.8421** (perplexity 6.31); final eval 1.8532 (ppl 6.38) |
| Samples | Coherent short stories (`runs/tiny_gpu/samples.txt`), e.g. *"Once upon a time, there was a little girl named Lily. She loved to play outside…"* |

### 2. LoRA fine-tuning + held-out evaluation (`runs/sft_smollm2_lora`, `benchmarks/results/sft_eval.*`)

`forgelm-sft --config configs/sft_smollm2_lora.yaml` — SmolLM2-135M-Instruct on Dolly-15k (chat template, response-only loss).

| Metric | Value |
|---|---|
| Trainable parameters | 4,884,480 / 139,399,488 (**3.50%**, LoRA r=16, α=32 on all attention + MLP projections) |
| Training | 200 steps, effective batch 16 (4 × 4 accum), seq 512, 238,377 supervised tokens, **709.9 s**, bf16, 3.54 GB peak |
| Trainer best eval loss (bf16) | **2.0862** (ppl 8.05) |
| Held-out re-evaluation (32 examples, fp32) | base **2.2619** (ppl 9.60) → adapter **2.0847** (ppl 8.04), **Δ −0.1773** |

### 3. Multi-process CPU scaling with real `torchrun` workers (`benchmarks/results/cpu_ddp_scaling.*`)

`benchmarks/bench_cpu_scaling.py` — 1.77M-param GPT, fp32, global batch 16 × seq 128 = 2048 tokens/step, gloo, 12 timed steps after 2 warm-up steps. `OMP_NUM_THREADS` is split across ranks and gradient accumulation shrinks 4 → 2 → 1 so every world size processes the same global batch.

| World size | Threads/rank | Grad-accum | Step ms (median) | Tokens/s | Speedup | Scaling efficiency |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 14 | 4 | 1,162.7 | 1,761 | 1.00× | 100.0% |
| 2 | 7 | 2 | 887.7 | 2,307 | 1.31× | 65.5% |
| 4 | 3 | 1 | 232.3 | 8,817 | 5.01× | 125.1% |

Why super-linear? At world=1 the tiny model spends most of its step in Python/optimizer overhead and inefficient 14-thread intra-op parallelism on small matrices; four ranks processing one microbatch each with 3 threads are far more efficient. This is a **plumbing + relative throughput** check for real multi-process DDP, not a GPU scaling claim (see the honesty notes).

### 4. Multi-rank correctness on `gloo` (local, CPU)

| Layout | Evidence |
|---|---|
| DDP=2, FSDP2=2 | `tests/test_distributed.py::test_ddp_and_fsdp2_match_end_to_end`; smoke runs in `runs/smoke_ddp2`, `runs/smoke_fsdp2` |
| TP=2 | `test_tensor_parallel_matches_single_process` — the same weights loaded into TP=2 match single-process logits, loss and every parameter gradient (atol 2e-5); smoke in `runs/smoke_tp2` |
| PP=2 (GPipe and 1F1B) | `test_pipeline_parallel_matches_single_process` — identical loss in both schedules; smokes in `runs/smoke_pp2` |
| PP=2 × DP=2 | smoke in `runs/smoke_pp2dp2` |
| TP=2 × PP=2 | smoke in `runs/smoke_tp2pp2` |
| **TP=2 × PP=2 × DP=2 (8 processes)** | `runs/smoke_3d_tp2_pp2_dp2` — 3 steps, train loss 6.9407 → 6.8595, eval 6.7646, all 8 ranks in one job |

### 5. Single-GPU benchmark sweep (`benchmarks/results/gpu_single_device.*`)

`benchmarks/bench_gpu.py --config configs/tiny_gpu.yaml` — 11.0M-param GPT, seq 256, median of 30 timed iterations after 10 warm-up iterations (fwd + bwd + AdamW step). Peak memory is `torch.cuda.max_memory_allocated()`.

| dtype | micro-batch | step ms | tokens/s | TFLOP/s (est, `6·N·T`) | peak GB |
|---|---:|---:|---:|---:|---:|
| fp32 | 32 | 239.1 | 34,266 | 2.27 | 1.84 |
| fp32 | 64 | 679.8 | 24,102 | 1.59 | 3.55 |
| bf16 | 32 | 119.5 | 68,545 | 4.53 | 1.41 |
| bf16 | 64 | 213.1 | 76,872 | 5.08 | 2.67 |
| fp16 | 32 | 126.3 | 64,858 | 4.29 | 1.41 |
| fp16 | 64 | 221.7 | 73,904 | 4.88 | 2.67 |

The full 18-row table is in `benchmarks/results/gpu_single_device.md`. **Caveat (read this before quoting):** this laptop's GPU power limit is controlled by vendor software and flipped between 60 W / P0 (~1935 MHz) and 25 W / P3–P5 (~435–1500 MHz) during the session, changing step times by ~3–4×. The table above uses the rows measured in the 60 W state and recorded in the saved JSON; small-batch bf16/fp16 rows in that JSON (batches 1–8) were caught during clock transitions and are visibly distorted (a second run measured 41.9 ms for bf16 batch 1 vs 122.4 ms in the saved table). The script now records the `nvidia-smi` power state in every JSON.

### 6. KV cache: when it helps and when it does not (`benchmarks/results/gpu_inference_medium.*`, `gpu_single_device.*`)

Greedy decoding, prompt 256 + 256 new tokens, 78.7M-param GPT (`configs/bench_inference_medium.yaml`, 1024 context, fp32), measured while the GPU was power-capped at 25 W (same state for both arms, so the ratio is meaningful and the absolute tok/s is pessimistic):

| batch | with KV cache | without cache | speedup |
|---:|---:|---:|---:|
| 1 | 17.71 s (14.5 gen tok/s) | 26.54 s (9.6 gen tok/s) | **1.50×** |
| 2 | 17.77 s (28.8 gen tok/s) | 51.07 s (10.0 gen tok/s) | **2.87×** |

For the tiny 11M model at prompt 32 + 128 new tokens the cache is neutral (0.90–1.03×): per-token generation is launch-latency bound, and the cached path's GQA `repeat_interleave` + cache writes cost as much as recomputing a 32-token prefix. That negative result is kept in the results file — the cache is an algorithmic win that only shows up once the recomputed prefix is large relative to launch overhead.

### 7. Tests and static checks

- `pytest`: **55 passed** (includes multi-process gloo tests for TP/PP/DDP/FSDP2 parity, resume determinism, and Studio UI API/static/training-subprocess tests), ~45–90 s on this laptop.
- `ruff check src tests benchmarks`, `ruff format --check`, `mypy` (30 source files): clean.

## Kaggle 2× T4 results (NCCL, measured)

The laptop has **one** 4 GB GPU and Windows PyTorch has **no NCCL** (`torch.distributed.is_nccl_available() == False`), so real multi-GPU runs were executed on Kaggle's free **GPU T4 ×2** session (2026-12-22): 2× Tesla T4 (14.56 GB, sm_75), PyTorch 2.11.0+cu130, CUDA 13.0, Python 3.13.16. Raw files: `benchmarks/results/kaggle_parallel.{json,md}` and `kaggle_parallel_extended.{json,md}`; notebook: `notebooks/kaggle/01_2xt4_parallel_benchmark.ipynb`.

Same 12.9M-param GPT as `configs/kaggle/bench_base.yaml` (4 layers, d_model 512, 8/4 heads, SwiGLU 1408, untied embeddings, vocab 1024, seq 256, micro-batch 4, global batch 16 = 4,096 tokens/step, fp16, AdamW lr 6e-4). Step time is the median over timed steps after dropping the first 20%; speedup is tokens/s relative to `single`; TFLOP/s uses the trainer's per-token estimator (6·N plus the causal-attention term).

| case | ranks | TP×PP×DP | step ms | tokens/s | vs single | TFLOP/s (est.) | peak GB | loss first → last |
|---|---:|---|---:|---:|---:|---:|---:|---|
| `single` | 1 | 1×1×1 | 63.6 | 64,425 | 1.00× | 5.37 | 0.349 | 6.9478 → 5.4122 |
| `ddp2` | 2 | 1×1×2 | 45.8 | 89,524 | **1.39×** | 7.47 | 0.397 | 6.947 → 5.4066 |
| `fsdp2` | 2 | 1×1×2 | 92.6 | 44,238 | 0.69× | 3.69 | 0.246 | 6.947 → 5.4085 |
| `tp2` | 2 | 2×1×1 | 109.2 | 37,499 | 0.58× | 3.13 | 0.212 | 6.9447 → 5.4519 |
| `pp2` (1F1B) | 2 | 1×2×1 | 38.9 | 105,418 | **1.64×** | 8.79 | 0.223 | 6.9452 → 5.3292 |
| `pp2_gpipe` | 2 | 1×2×1 | 40.0 | 102,358 | 1.59× | 8.54 | 0.284 | 6.9452 → 5.8533 |

`pp2_gpipe` ran 12 steps (10 timed, from the extended cell) while the first five rows ran 40 steps (32 timed). The other two extended cases, `tp2pp2` (4 ranks) and `tp2pp2dp2` (8 ranks), **failed with exit 1** on the 2-GPU node and are recorded as such in `kaggle_parallel_extended.*`.

What the numbers show:

- **Pipeline parallelism wins on 2× T4 at this size: 1.64× (1F1B) and 1.59× (GPipe) over one GPU.** Each stage holds half the layers and 1F1B overlaps the two micro-batch streams; with `P=2, M=4` the ideal bubble is `(P−1)/(M+P−1)=20%`, so the ideal speedup is `2×0.8=1.6×` — 1.64× is right on that model. 1F1B is ~3% faster than GPipe (38.9 vs 40.0 ms) with lower peak memory (0.223 vs 0.284 GB).
- **DDP=2 reaches 1.39× (69.5% efficiency)**, consistent with a ~26 MB fp16 gradient all-reduce per step over PCIe and a 45.8 ms step at this model size. DDP and FSDP2 share initialization and their losses track each other (5.4066 vs 5.4085).
- **FSDP2=2 is slower than DDP (0.69× vs single) but uses 38% less peak memory (0.246 vs 0.397 GB).** On a 12.9M model the per-block all-gather/reduce-scatter cost dominates; FSDP pays off when parameter memory is the constraint.
- **TP=2 is 0.58×** — per-layer all-reduce latency on a small model whose compute is far too small to hide it, even on 2 T4s in one host. That is the "TP wants big models and NVLink" effect, measured rather than asserted.
- **No NCCL throughput is claimed for 2D/3D** (`tp2pp2`, `tp2pp2dp2`): oversubscribed ranks on 2 GPUs did not complete. The functional 3D proof remains the 8-process CPU/`gloo` smoke in §4 above.

### Megatron-Core 0.21.0 comparison (measured, same 2× T4 session)

`notebooks/kaggle/02_megatron_core_comparison.ipynb` ran NVIDIA **Megatron-Core 0.21.0** (`GPTModel`, `get_gpt_layer_local_spec`, `initialize_model_parallel`) on the same 12.9M GPT shape and 2× T4 environment (`single`, `ddp2`, `tp2`, `pp2`; 40 steps, 32 timed; fp16 with fp32 master weights; static loss scale ×256). Raw files: `benchmarks/results/megatron_core/{single,ddp2,tp2,pp2}.json`; all four are `status: ok`, `master_weights: true`, `loss_finite: true`.

| case | ForgeLM step ms | MC step ms | ForgeLM vs single | MC vs single | ForgeLM peak GB | MC peak GB |
|---|---:|---:|---:|---:|---:|---:|
| `single` | 63.58 | 92.56 | 1.00× | 1.00× | 0.349 | 0.391 |
| `ddp2` | 45.75 | 58.02 | 1.39× | **1.60×** | 0.397 | 0.416 |
| `tp2` | 109.23 | 106.69 | 0.58× | 0.87× | 0.212 | 0.232 |
| `pp2` | 38.85 | 67.98 | **1.64×** | 1.36× | 0.223 | 0.288 |

What the comparison shows (read the caveats first):

- **Megatron-Core is slower per step on `single` (1.46×), `ddp2` (1.27×) and `pp2` (1.75×), and slightly faster only on `tp2` (0.98×).** This is not a production-speed verdict: the local spec uses eager bmm+softmax attention, while ForgeLM uses `F.scaled_dot_product_attention`; no Transformer Engine or fused softmax is enabled. Megatron-Core with TE/fused kernels is the production-speed path. Compare the scaling curves and memory.
- **MC `ddp2` scales better than ForgeLM (1.60× vs 1.39×)**, while **ForgeLM `pp2` scales better than MC `pp2` (1.64× vs 1.36×)**; MC peak memory is higher in every case.
- **Loss values are not comparable across stacks:** ForgeLM trains on TinyShakespeare (`6.9478 → 5.4122`), MC generates uniform random tokens from vocab 1024 (`6.9869 → 6.9531`, near `ln(1024)=6.931`). TFLOP/s estimators also differ (ForgeLM includes the causal-attention term; MC uses plain `6·N·T`).
- MC was run for these four cases only (no `fsdp2` or `pp2_gpipe`). Everything here is one 2× T4 session at 12.9M params / fp16; do not generalise.

GitHub Actions CI passes on GitHub-hosted runners (`ci` run 1 on `eb00ba8`, success). Runbook: [`docs/KAGGLE.md`](docs/KAGGLE.md); full tables and caveats: [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) §7.2.

## Quickstart

```bash
# 1) Install (Python 3.11; CPU or CUDA PyTorch)
python -m venv .venv && . .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev,serve]"
pip install -e ".[sft]"                               # optional: LoRA SFT stack

# 2) Prepare data (trains a BPE tokenizer and writes memory-mapped token shards)
forgelm-prepare --dataset tinystories   --out-dir data/tinystories --vocab-size 4096 --num-train-docs 20000
forgelm-prepare --dataset tinyshakespeare --out-dir data/shakespeare --vocab-size 1024

# 3) Train from scratch (single GPU; bf16 on Ampere+, fp16 on T4)
forgelm-train --config configs/tiny_gpu.yaml
forgelm-train --config configs/tiny_gpu.yaml --set train.max_steps=20 --set train.output_dir=runs/tiny_smoke

# 4) Multi-process runs with torchrun (rank layout is derived from world size + tp/pp)
torchrun --standalone --nproc_per_node=4 -m forgelm.train --config configs/tiny_cpu_ddp.yaml \
  --set parallel.data_parallel_backend=ddp
torchrun --standalone --nproc_per_node=4 -m forgelm.train --config configs/tiny_cpu_ddp.yaml \
  --set parallel.tensor_parallel_size=2 --set parallel.pipeline_parallel_size=2 \
  --set model.tie_embeddings=false --set train.max_steps=4
torchrun --standalone --nproc_per_node=2 -m forgelm.train --config configs/tiny_cpu_ddp.yaml \
  --set parallel.data_parallel_backend=fsdp2

# 5) Generate from the exported model
forgelm-generate --model runs/tiny_gpu/model --prompt "Once upon a time" --max-new-tokens 120 --temperature 0.8 --top-k 50 --top-p 0.95 --seed 42

# 6) Serve it (OpenAI-style completions, SSE streaming, /metrics)
forgelm-serve --model runs/tiny_gpu/model --device cpu --port 8000
curl -s localhost:8000/v1/completions -H 'Content-Type: application/json' \
  -d '{"prompt":"Once upon a time","max_new_tokens":64,"temperature":0.8,"top_p":0.95}'

# 6b) Or open ForgeLM Studio in a browser (playground + config/train + benchmarks)
#     finds checkpoints under runs/, datasets under data/, results under benchmarks/
forgelm-serve --studio --device auto --port 8000
#     then open http://localhost:8000

# 7) LoRA fine-tune + held-out eval (needs the sft extra; Linux/CUDA recommended, CPU works)
forgelm-sft --config configs/sft_smollm2_lora.yaml
python benchmarks/eval_sft.py --config configs/sft_smollm2_lora.yaml --adapter runs/sft_smollm2_lora/best_adapter
```

Reproduce the benchmarks:

```bash
pytest -q
python benchmarks/bench_gpu.py --config configs/tiny_gpu.yaml
python benchmarks/bench_gpu.py --config configs/bench_inference_medium.yaml --skip-train \
  --prompt-len 256 --max-new-tokens 256 --infer-batch-sizes 1,2 \
  --out benchmarks/results/gpu_inference_medium.json --md benchmarks/results/gpu_inference_medium.md
python benchmarks/bench_cpu_scaling.py --world-sizes 1,2,4 --steps 12
```

> Windows notes: set `CUDA_VISIBLE_DEVICES=''` for CPU-only `torchrun` jobs; redirect `torchrun` stdout/stderr to files; `$env:USE_HUB_KERNELS='NO'` avoids transformers 5.x downloading Triton/Hub kernels on Windows (the SFT scripts already set it).

## ForgeLM Studio (browser UI)

`forgelm-serve --studio` serves a local single-page app (no build step, no external CDN) over the same validated config, trainer and inference engine:

- **Playground** — pick any exported checkpoint discovered under `runs/*/model`, `runs/studio/*/model` or `models/*` (the one with the lowest recorded val loss is auto-loaded; `--model <dir>` forces a starting checkpoint), tune temperature / top-k / top-p / max new tokens / seed / stop sequences, stream the answer token by token, and inspect finish reason, token counts, latency and tok/s. Prompt token counts respect the loaded model's `max_seq_len`.
- **Configure & Train** — edit architecture fields (`n_layers`, `d_model`, `n_heads`, `n_kv_heads`, `d_ff`, `max_seq_len`, dropout, tied embeddings) and training fields (`max_steps`, batch sizes, LR schedule, precision, seed, device), see a live parameter estimate and **live pydantic validation** against the same `Config` used by the CLI plus a full YAML preview, then launch a single-process `forgelm.train` job in the background with live step/loss chart, metrics and log tail. Finished jobs export to `runs/studio/<job>/model` and can be loaded straight into Playground.
- **Benchmarks** — renders the committed 2× T4 ForgeLM and Megatron-Core comparison JSON (with the caveats and not-yet-measured list).

The UI calls `/api/studio/*` routes (`state`, `models/load`, `tokenize`, `generate`, `validate`, `train`, `train/status`, `train/stop`, `benchmarks`); tests are in `tests/test_studio.py`. Studio training is deliberately **single-process** (`tp=pp=dp=1`) — distributed runs are still launched with `torchrun` as in step 4. `data/` and `runs/` are not committed: on a fresh clone, run `forgelm-prepare` first and either train from the Configure & Train tab or run `forgelm-train` once. The Studio has no auth and is meant for localhost use. Use `--workspace <dir>` if you launch it from outside the repository root.

Try it with the 11M TinyStories checkpoint: choose `tiny_gpu` and prompt `Once upon a time, there was a little girl named Lily who loved to play in the garden.` — the model continues the story. These are from-scratch completion models, not instruction-tuned chat assistants.

## Repository layout

```
forgelm/
├── src/forgelm/
│   ├── config.py            pydantic v2 configs, cross-field validation, overrides, fingerprints
│   ├── train.py             forgelm-train CLI (--config, --set dotted.key=value)
│   ├── data/                ByteBPETokenizer, PackedTokenDataset, forgelm-prepare
│   ├── models/              layers.py (RMSNorm, RoPE, SwiGLU, GQA, KV cache), transformer.py
│   ├── parallel/            mappings.py (rank grid + groups), layers.py (TP), pipeline.py (GPipe/1F1B),
│   │                        data_parallel.py (DDP, FSDP2, grad clip), distributed.py (init/destroy)
│   ├── training/            trainer.py (loop, eval, resume, export), checkpoint.py, metrics.py
│   ├── inference/           generate.py (KV-cache sampling, streaming, forgelm-generate)
│   ├── serve/               app.py (FastAPI API), web.py + studio.py + static/ (ForgeLM Studio UI)
│   └── sft/                 train_sft.py (explicit LoRA SFT loop, forgelm-sft)
├── benchmarks/              bench_gpu.py, bench_cpu_scaling.py, kaggle_parallel_bench.py,
│   │                        bench_megatron_core.py, eval_sft.py
│   └── results/             saved JSON + Markdown for every local benchmark
├── configs/                 tiny_gpu, tiny_cpu_ddp, bench_inference_medium, sft_smollm2_lora, kaggle/bench_base
├── notebooks/kaggle/        01_2xt4_parallel_benchmark.ipynb, 02_megatron_core_comparison.ipynb
├── tests/                   55 tests incl. multi-process gloo parity and Studio UI tests
├── docs/                    ARCHITECTURE, PARALLELISM, BENCHMARKS, KAGGLE, INTERVIEW_GUIDE, RESUME
├── Dockerfile, .github/workflows/ci.yml, .pre-commit-config.yaml, LICENSE (MIT)
```

`data/` and `runs/` (datasets, checkpoints, run logs, exported models) are git-ignored local artefacts. The committed evidence is `benchmarks/results/*.json` + `*.md`; the paths into `runs/` referenced in the docs point to the original local run directories and are recreated by re-running the commands above.

## Documentation

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — module-by-module design, data flow, config system, checkpoint formats, trainer, serving.
- [`docs/PARALLELISM.md`](docs/PARALLELISM.md) — the deep dive: rank layout, TP layer math, GPipe vs 1F1B schedule, manual pipeline-DP, FSDP2 constraints, how the parity tests prove correctness, and how this maps to Megatron-LM / Megatron-Core / DeepSpeed / FSDP.
- [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) — methodology, raw tables, caveats, the Kaggle 2× T4 NCCL results and the Megatron-Core 0.21.0 comparison.
- [`docs/KAGGLE.md`](docs/KAGGLE.md) — runbook and measured status for the 2× T4 notebooks.
- [`docs/INTERVIEW_GUIDE.md`](docs/INTERVIEW_GUIDE.md) — screening-question mapping, 2-minute pitch, likely follow-up questions with answers, live demo script.
- [`docs/RESUME.md`](docs/RESUME.md) — resume bullets, LinkedIn blurb and honest framing tips.

## Honest limitations

- **Multi-GPU evidence is one Kaggle 2× T4 session** (2 GPUs, PCIe host, fp16, 12.9M model): measured runs are `single`, `ddp2`, `fsdp2`, `tp2`, `pp2`, `pp2_gpipe`. The oversubscribed 2D/3D cases (`tp2pp2`, `tp2pp2dp2`) did not complete on 2 GPUs; 3D composition is proven functionally by the 8-process CPU/`gloo` smoke, not by NCCL throughput. Nothing was measured on more than 2 GPUs or over NVLink.
- **Megatron-Core comparison is a single plain-PyTorch local-spec run** (`notebooks/kaggle/02_megatron_core_comparison.ipynb`, `megatron-core==0.21.0`, same 2× T4 session, 12.9M model, fp16, 40 steps; no `fsdp2`/`pp2_gpipe` rows). The local spec uses eager bmm+softmax attention vs ForgeLM's SDPA, so per-step speed is not a kernel-for-kernel comparison; both stacks also train on different data (TinyShakespeare vs random tokens), so losses are not comparable. Details in `docs/BENCHMARKS.md` §7.2.
- **3D parallelism (TP×PP×DP = 2×2×2) was only run as an 8-process CPU smoke test** (loss decreases, all stages/ranks participate). No throughput claims are made for it.
- **CPU DDP "super-linear" scaling** is a thread-inefficiency artefact at world=1 on a tiny model, not a general result.
- **GPU benchmark power-state volatility** on this laptop (vendor-controlled 60 W ↔ 25 W flips) means absolute GPU numbers should be read with the power state in mind; memory figures are deterministic.
- **Dockerfile is unverified** — Docker daemon is not running on the dev laptop. **GitHub Actions CI passes** on GitHub-hosted runners (`ci` run 1 on commit `eb00ba8`, success).
- **FSDP2 is supported only with `tp_size == 1` and `pp_size == 1`** (combining FSDP2 with TP/PP is explicitly rejected or unsupported); with `pp_size > 1` data parallelism uses manual gradient all-reduce rather than DDP; pipeline parallelism requires untied embeddings; TP requires `n_kv_heads % tp_size == 0` (no KV-head replication); there is no sequence parallelism, no FP8, no Transformer Engine kernels, no FlashAttention integration (attention uses `scaled_dot_product_attention`).
- **SFT split:** Dolly-15k has no test split, so the trainer holds out a random 100-example split from the first 3,100 training rows (seed 42) and the reported eval score covers 32 of them (8 batches × 4). It is a held-out sanity signal, not a benchmark.

## License

MIT — see [LICENSE](LICENSE). Author: Aditya Kumar Choudhary.
