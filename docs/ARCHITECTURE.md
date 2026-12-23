# ForgeLM Architecture

This document explains how the pieces fit together: configuration, data, model, parallelism, training loop, checkpointing, inference/serving and SFT. For the parallelism mechanics in depth see [`PARALLELISM.md`](PARALLELISM.md); for measured numbers see [`BENCHMARKS.md`](BENCHMARKS.md).

## 1. Package map

```
src/forgelm/
├── config.py                 pydantic v2 schemas + validation + fingerprint + LR schedule
├── utils.py                  seeding, device selection, logging, RNG state, parameter counting
├── train.py                  forgelm-train CLI: load YAML, apply --set overrides, init dist, Trainer
├── data/
│   ├── tokenizer.py          byte-level BPE: train_bpe(), ByteBPETokenizer (encode/decode/save/load)
│   ├── prepare.py            forgelm-prepare: download → tokenizer → token shards → meta.json
│   └── dataset.py            PackedTokenDataset: memory-mapped shards, deterministic batch sampling
├── models/
│   ├── layers.py             RMSNorm, RoPE (split-half), GQA attention, SwiGLU, KV-cache helpers
│   └── transformer.py        GPTModel: pipelining-aware stages (embed → layers → norm/head), loss
├── parallel/
│   ├── mappings.py           rank ↔ (dp, pp, tp) coordinates + process-group construction
│   ├── distributed.py        init/destroy process group, device selection, gloo/nccl selection
│   ├── layers.py             ColumnParallelLinear, RowParallelLinear, VocabParallelEmbedding
│   ├── pipeline.py           GPipeSchedule, OneForwardOneBackwardSchedule, PipelineSchedule base
│   └── data_parallel.py      DDP / FSDP2 (fully_shard) wrapping, grad-norm clipping, DTensor helpers
├── training/
│   ├── trainer.py            Trainer: build → wrap → optimise → eval → save/export → samples
│   ├── checkpoint.py         consolidate/reshard state dicts, save/load, DCP, export, pruning
│   └── metrics.py            JSONL + TensorBoard + optional W&B logging, throughput/MFU estimates
├── inference/
│   └── generate.py           load_inference_model, generate(), stream_generate(), forgelm-generate CLI
├── serve/
│   └── app.py                FastAPI app: /v1/completions (+SSE), /v1/models, /healthz, /metrics
└── sft/
    └── train_sft.py          forgelm-sft: explicit LoRA SFT loop on transformers + peft
```

## 2. Configuration (`config.py`)

Every config is a pydantic v2 model with `extra="forbid"` (a typo in a YAML key fails fast instead of silently using a default). Sections: `model`, `train`, `parallel`, `data`.

- `ModelConfig` derives `head_dim` and `kv_group_size`, validates divisibility (`d_model % n_heads`, `n_heads % n_kv_heads`, even `head_dim` for RoPE) and provides an **analytic parameter count** (`num_parameters()`) that tests check against the materialised model.
- `ParallelConfig`: `tensor_parallel_size`, `pipeline_parallel_size`, `data_parallel_backend` (`ddp` | `fsdp2`), `pipeline_schedule` (`1f1b` | `gpipe`), `fsdp_mixed_precision`, `fsdp_cpu_offload`.
- `TrainConfig`: steps, batch sizes, LR schedule, AdamW hyper-parameters, precision (`auto` | `bf16` | `fp16` | `fp32`), eval/log/save intervals, checkpoint retention, resume, TensorBoard/W&B, `compile`, `deterministic`.
- `Config` cross-validates model and parallelism: `seq_len <= max_seq_len`, `d_model`/`n_heads`/`n_kv_heads` divisible by `tp_size`, untied embeddings required for `pp_size > 1`, FSDP2 rejected with TP/PP, `global_batch_size` divisible by `micro_batch_size`.
- `microbatch_plan(global_batch, micro_batch, dp_size)` returns the gradient-accumulation factor `global_batch_size / (micro_batch_size * dp_size)` and rejects non-integer plans.
- `resolve_precision` maps `auto` to bf16 on Ampere+ CUDA, fp16 on older CUDA (e.g. T4), fp32 on CPU.
- `Config.fingerprint()` hashes the semantic config; resume checks it and refuses to continue a run with an incompatible config.
- Overrides: `forgelm-train --config x.yaml --set train.max_steps=20 --set model.tie_embeddings=false` (YAML-parsed values, dotted paths).

## 3. Data pipeline

1. `forgelm-prepare --dataset {tinystories,tinyshakespeare,wikitext2,text}` downloads/loads raw documents, trains a **byte-level BPE tokenizer** from scratch (`vocab_size` merges on a byte-pretokenized sample, deterministic tie-breaking), encodes documents separated by `<|endoftext|>`, and writes `train.bin`, `val.bin`, `tokenizer.json`, `meta.json`. Token ids are stored as `uint16` (or `uint32` for vocab > 65,535).
2. `PackedTokenDataset` memory-maps the shards; `get_batch(indices)` gathers `index → index + seq_len + 1` slices and returns `(x, y)` where `y` is shifted by one.
3. Sampling is deterministic per `(seed, step, dp_rank)`:
   - `sample_batch_indices(n, batch, step, seed, dp_rank, dp_size)` gives each DP rank different non-overlapping batches for the same step, so DDP sees a proper global batch.
   - `eval_batch_indices(n, batch, batch_idx, dp_rank, dp_size)` assigns **distinct, non-overlapping** validation batches across DP ranks; `evaluate()` averages them with an `all_reduce(SUM)` over the DP group.

Local prepared datasets: TinyStories (4,575,274 train / 102,682 val tokens, vocab 4096, eos 256) and TinyShakespeare (408,638 / 44,606 tokens, vocab 1024).

## 4. Model (`models/`)

A pre-norm decoder-only GPT in the Megatron-LM / Llama family:

- **RMSNorm** computed in fp32 via `F.rms_norm`, cast back to the input dtype.
- **RoPE** with the split-half ("rotate half") convention, precomputed cos/sin tables up to `max_seq_len`, applied with `start_pos` offset so KV-cached decoding reuses the same tables.
- **Causal GQA attention**: Q/K/V projections are TP-aware, KV heads can be fewer than Q heads (`n_heads // n_kv_heads` queries share each KV head via `repeat_interleave`), attention uses `F.scaled_dot_product_attention(..., is_causal=seq_len > 1)` and writes into the per-layer KV cache when decoding.
- **SwiGLU MLP**: `down(silu(gate(x)) * up(x))`, with gate/up column-parallel and down row-parallel.
- **Tied or untied embeddings**: `tie_embeddings=True` shares the embedding matrix with the output head (implementation reuses the same `VocabParallelEmbedding` parameter in `compute_logits`); `pp_size > 1` requires untied weights because first and last stages live on different ranks.
- **Loss**: `F.cross_entropy` in fp32 with `ignore_index=-100`, used by SFT-style masking and tests; training uses mean next-token CE.

**Pipeline-aware structure**: `GPTModel` owns only the layers in `[layer_start, layer_end)` computed from `(n_layers, pp_size, pp_rank)`, stored in an `nn.ModuleDict` keyed by **global** layer index (`layers.4.*` always means layer 4). The first stage owns the embedding + dropout; the last stage owns the final norm + output projection. `forward()` is only valid for `pp_size == 1`; pipeline schedules call `embed()`, `forward_layers()`, `compute_logits()` and `compute_loss()` directly. This is what makes consolidated checkpoints merge cleanly across stages: names never collide and shard specs can be derived from module types (`module_shard_specs`).

## 5. Parallelism layer (`parallel/`)

- **`mappings.py`** — `rank = dp_rank * (pp_size * tp_size) + pp_rank * tp_size + tp_rank` (TP fastest, PP next, DP slowest). `build_parallel_groups()` constructs TP, PP, DP and "DP-within-one-TP/PP-coordinate" groups with `dist.new_group` in a single deterministic nested loop (collective call order must match on every rank). It also records `prev_pp_global_rank` / `next_pp_global_rank` for pipeline sends. Details and the worked rank table are in `PARALLELISM.md`.
- **`layers.py`** — Megatron-style TP layers: weights are stored **sharded** on each rank (no full-weight master copy), forward path stays sharded through attention heads and the MLP hidden dimension, and autograd functions insert an all-reduce in backward (for column-parallel outputs entering a row-parallel layer) and in forward (after the row-parallel output). `VocabParallelEmbedding` pads vocab to a multiple of `tp_size`, masks out-of-range targets in the loss and trims padding on export.
- **`pipeline.py`** — `PipelineSchedule` base holds communication helpers (`isend`/`irecv` on `pp_group`, bounded pending-send queue), `_broadcast_loss` and `run_forward_only`. `GPipeSchedule` runs all forwards then all backwards; `OneForwardOneBackwardSchedule` interleaves warm-up forwards, steady-state 1F1B and cooldown backwards. Both accumulate gradients in place via explicit `torch.autograd.backward` on microbatch activations, scale by `1/num_microbatches`, and support a static `backward_scale` for fp16.
- **`data_parallel.py`** — `wrap_data_parallel()` selects DDP, FSDP2, or no wrapper:
  - DDP: `DistributedDataParallel(model, process_group=dp_group, broadcast_buffers=False, gradient_as_bucket_view=True)`, used with `no_sync()` for non-final microbatches.
  - FSDP2: `fully_shard` on each transformer block and the root with an optional `MixedPrecisionPolicy` (param dtype bf16/fp16, fp32 reduction) and `CPUOffloadPolicy`; gradient sync toggled per microbatch via `set_fsdp_grad_sync`.
  - PP > 1: DDP cannot be used (stages bypass `DDP.forward`), so the model is returned unwrapped and the trainer all-reduces gradients across `dp_group` after the pipeline step (weights are broadcast at start-up).
  - `grad_norm_and_clip()` handles plain tensors, TP-sharded gradients (reduce across `tp_group`) and FSDP2 DTensor gradients (reduce local shards across `dp_group`), always computing the norm in fp64.

## 6. Trainer (`training/trainer.py`)

Startup sequence in `Trainer.__init__`:

1. Resolve grad-accum plan, precision, output dirs and run fingerprint.
2. Seed RNG; reject bf16 on unsupported GPUs; reject FSDP2+TP.
3. Build `GPTModel` (optionally `torch.compile` when `pp_size == 1`), move to device, wrap for data parallelism.
4. Build optimizer (AdamW with weight decay on ndim ≥ 2 only; fused CUDA kernel except under FSDP2) and optional `GradScaler` for fp16.
5. For PP > 1: build the pipeline schedule and broadcast weights within each DP replica; for PP == 1: nothing extra. For fp16 pipelines, use static loss scaling (`backward_scale=256.0`) and unscale gradients before clipping.
6. Load token sampler and validation dataset; initialise metrics writers.

Each step (`train()` loop):

- cosine LR with linear warm-up from `cosine_lr(step, ...)`;
- `_train_step` either runs the pipeline schedule (one `run_step(micro_batches)` call returning a float loss on **every** rank), or accumulates over `grad_accum` microbatches with autocast and per-microbatch scaling;
- `_clip_and_step` computes global grad norm, clips, steps the optimizer/scaler;
- metrics: loss, LR, grad norm, step ms, tokens/s, estimated TFLOP/s and MFU (peak-FLOP table per GPU), GPU memory; written to `metrics.jsonl` (+ optional TensorBoard/W&B);
- periodic evaluation (eval mode, no grad, DP-averaged), best-checkpoint tracking, saving, pruning (`keep_last_k`), and at the end: export of the consolidated model directory and a few greedy/temperature samples to `samples.txt`.

Resume: on startup, if `train.resume` and a checkpoint exists, the trainer validates the fingerprint and restores model, optimizer, step, tokens seen, best val loss and (single-process) RNG state. `tests/test_resume.py::test_interrupted_training_resumes_identically` proves an interrupted-then-resumed run matches an uninterrupted one.

## 7. Checkpoint formats (`training/checkpoint.py`)

| Format | Written by | Contents |
|---|---|---|
| Consolidated checkpoint | TP/PP/DDP training, every `save_interval` | `model.pt` (full state dict gathered to rank 0), `optim/rank_XXX.pt` (per-rank optimizer shard), `meta.pt` (step, tokens, fingerprint, parallel sizes, model config), `latest.txt` |
| DCP checkpoint | FSDP2 training | `dcp/` (sharded model+optimizer via `torch.distributed.checkpoint`) plus rank-0 `model.pt` export |
| Export directory | end of training | `model.pt`, `config.json`, `tokenizer.json` — single-process loadable by `forgelm-generate` / `forgelm-serve` |

Consolidation uses declared shard specs: column-parallel → gather dim 0, row-parallel → gather dim 1, vocab-parallel → gather dim 0 + trim padding to `vocab_size`, replicated → copy; pipeline stages are merged with `all_gather_object` over `pp_group`. Loading does the exact inverse (`chunk` per TP rank, vocab padding re-applied), so a checkpoint trained with TP=1/PP=1 can be loaded into TP=2|PP=2 and vice versa — this is how the parity tests and cross-layout loading work.

## 8. Inference and serving (`inference/`, `serve/`)

- `load_inference_model(dir)` reads `config.json`, `model.pt` and `tokenizer.json`, builds a `GPTModel`, loads weights strictly and puts it in eval/no-grad mode.
- `generate()` supports greedy (`temperature=0`) and temperature/top-k/top-p sampling with an optional `torch.Generator` seed, EOS stopping and length limits. With `use_cache=True` it prefills the prompt once into per-layer KV caches and decodes one token per step at `start_pos = position`; `stream_generate()` yields deltas for SSE.
- `serve/app.py` wraps one model in a thread-safe `InferenceEngine` (generation runs in a worker thread under a lock, keeping the asyncio loop responsive) behind FastAPI:
  - `POST /v1/completions` — OpenAI-style request/response, `stream: true` returns SSE chunks ending with `data: [DONE]`, supports `stop` strings, `seed`, `top_k`, `top_p`, `temperature`; pydantic validation returns 422 on bad input; prompt length is checked against `max_seq_len - max_new_tokens`.
  - `GET /v1/models`, `GET /healthz`, `GET /metrics` (Prometheus text counters: requests, errors, prompt/generated tokens, generation seconds).
  - Optional bearer auth (`--api-key` or `FORGELM_API_KEY`), per-request id and logging middleware.
- **ForgeLM Studio** (`serve/studio.py`, `serve/web.py`, `serve/static/`) is a local browser UI served by `forgelm-serve --studio --workspace .`:
  - `StudioService` discovers exported checkpoints (`runs/*/model`, `runs/studio/*/model`, `runs/*/checkpoints/best`, `models/*`) and datasets (`data/*` with token shards), validates the same pydantic `Config` the CLI uses, and owns a background `TrainJobManager` that runs `python -m forgelm.train` as a single-process subprocess (`tp=pp=dp=1`) with output under `runs/studio/<job_id>/`.
  - `create_studio_app()` serves the static single-page app and `/api/studio/*` endpoints: `state`, `models/load`, `tokenize`, `generate` (JSON or SSE), `validate`, `train`, `train/status`, `train/stop`, `benchmarks`. Benchmark tables are read from the committed `benchmarks/results/*.json` files, so the UI cannot show fabricated numbers.
  - The Playground streams tokens from `InferenceEngine.stream_text_events()`; Configure & Train shows a live parameter estimate, validation errors/YAML preview, loss chart, metrics and log tail; completed jobs export a checkpoint that can be loaded straight back into the Playground.

## 9. SFT stack (`sft/train_sft.py`)

Deliberately separate from the from-scratch trainer: real fine-tuning usually starts from a Hugging Face checkpoint. `forgelm-sft` runs an explicit loop (no `Trainer`):

- loads `AutoModelForCausalLM` (`attn_implementation="sdpa"`, `use_kernels=False`, `USE_HUB_KERNELS=NO` to avoid transformers 5.x Hub-kernel downloads), attaches LoRA via `peft` on all attention + MLP projections;
- tokenises Dolly-15k with the model's chat template (or plain instruction format), **masks the prompt tokens** so loss is computed on the response only;
- cosine LR with warm-up, gradient accumulation, gradient clipping, bf16/fp16 autocast + `GradScaler` (auto-selected from the GPU), optional gradient checkpointing;
- holds out a random 100-example eval split (seed 42), evaluates every `eval_interval` on `eval_batches` batches, keeps the **best adapter**;
- writes before/after greedy samples, `summary.json`, `metrics.jsonl`, `sft_config.json`, the adapter and (optionally) merged fp32 weights.

`benchmarks/eval_sft.py` re-evaluates base vs adapter on the identical held-out batches in fp32 to remove autocast noise and to show a before/after number outside the training log.

## 10. Testing strategy

55 tests, all runnable on a laptop CPU:

- **Unit**: config validation and overrides, LR schedule, precision resolution, fingerprint stability, tokenizer round-trip/determinism/special tokens, dataset shapes/shift/errors, index sampling properties (coverage, no duplicates across DP ranks), analytic vs actual parameter count, causal-mask leakage check, KV-cache equivalence with full forward, gradient checkpointing equivalence, tied-embedding sharing, stage layer bounds and global layer-index state-dict keys, inference/serving endpoints (including SSE streaming, stop strings, auth, validation).
- **Studio (`tests/test_studio.py`)**: static UI assets and state discovery, JSON vs SSE generate parity, stop sequences, model switching and errors, config validation (vocab/heads/seq/batch/parallel), an end-to-end tiny training subprocess that exports a loadable checkpoint, stopping a running job, and benchmark evidence read from committed results.
- **Multi-process gloo (`tests/test_distributed.py`)**: spawns 2–3 real `torchrun`/subprocess ranks and compares **TP=2**, **PP=2 (1F1B and GPipe)** and **DDP=2 / FSDP2=2** against single-process references (logits, loss, gradients or trained weights), plus a resume-determinism test.
