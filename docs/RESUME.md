# Resume, LinkedIn and portfolio copy

Copy only the bullets whose numbers are in the repo. The ForgeLM 2× T4 NCCL numbers were measured on Kaggle on 2026-12-22 and can be quoted; the Megatron-Core comparison stays in the pending section until notebook 02 has run and its JSON is committed.

## Project entry (resume)

**ForgeLM — Distributed LLM Training Stack (Pure PyTorch)** — [github.com/AEX-WEX/forgelm](https://github.com/AEX-WEX/forgelm) · Python, PyTorch, CUDA, NCCL/gloo, FastAPI, LoRA/PEFT
- Built a Megatron-style GPT training stack from scratch: tensor parallelism (column/row-parallel linears, vocab-parallel embeddings, fwd/bwd all-reduce autograd regions), pipeline parallelism (GPipe and 1F1B schedules, explicit backward, async point-to-point activations), and data parallelism (PyTorch DDP, FSDP2 `fully_shard` with sharded DCP checkpoints, DTensor-aware gradient clipping), composable up to 3D TP×PP×DP.
- Verified numerical parity with multi-process gloo tests: TP=2 matches single-process logits, loss and all parameter gradients (`atol ≤ 2e-5`); PP=2 under both GPipe and 1F1B matches single-process gradients; DDP=2 vs FSDP2=2 match loss, grad norm, eval loss and exported weights; 8-process TP2×PP2×DP2 smoke run trains end-to-end. **47 tests**, ruff/mypy clean.
- Trained an 11M-parameter Llama-style GPT (RMSNorm, RoPE, SwiGLU, GQA) from random init on TinyStories on a 4 GB RTX 3050 laptop GPU: 6,000 steps / 24.6M tokens in 451 s (bf16), validation loss **1.8421** (ppl 6.31), 0.79 GB peak memory, coherent samples.
- Fine-tuned SmolLM2-135M-Instruct with LoRA (3.5% trainable params) on Dolly-15k using an explicit loop with response-only loss masking, cosine LR, best-adapter selection and merged export: held-out loss **2.2619 → 2.0847** (Δ −0.177, fp32 re-eval on 32 examples); 200 steps in 710 s at 3.54 GB peak.
- Implemented a resumable trainer (config fingerprints, model/optimizer/RNG restore proven deterministic by test), consolidated TP/PP checkpoint resharding across layouts, and an OpenAI-style FastAPI server (`/v1/completions` with SSE streaming, `/metrics`, bearer auth, validation) backed by KV-cached decoding.
- Benchmarked: real `torchrun` DDP on 1/2/4 CPU processes with fixed global batch (1.31× / 5.01× vs 1 process; 65.5% / 125.1% efficiency, with thread-oversubscription analysis); single-GPU sweep across fp32/bf16/fp16 × batch 1–64 (bf16 batch 64: 76.9k tokens/s, 5.08 TFLOP/s est., 2.67 GB); KV-cache on/off showing 1.50×–2.87× speedup for a 79M model at 256+256 tokens and a documented null result for tiny contexts.
- Ran the same 12.9M GPT over **NCCL on 2× Tesla T4 (Kaggle, fp16, 40 steps)**: `pp2` 1F1B **1.64×** (105.4k tokens/s, 0.22 GB peak) and `pp2_gpipe` 1.59× (102.4k tokens/s) versus one GPU — matching the 1.6× ideal for a 20% pipeline bubble, with 1F1B ~3% faster than GPipe at lower peak memory; `ddp2` 1.39× (89.5k tokens/s); `fsdp2` 0.69× but 38% lower peak memory than DDP (0.246 vs 0.397 GB); `tp2` 0.58× (collective-latency bound at this model size). Raw files `benchmarks/results/kaggle_parallel*.{json,md}`.

## Short version (2–3 bullets, for space-limited resumes)

- **ForgeLM** — Distributed LLM training stack in pure PyTorch: Megatron-style tensor + pipeline (GPipe, 1F1B) + data parallelism (DDP, FSDP2), consolidated/DCP checkpointing, 47 tests incl. multi-process numerical parity, 8-rank 3D smoke; on 2× T4 over NCCL: `ddp2` 1.39×, `pp2` 1.64× (ideal 1.6× for a 20% bubble), `fsdp2` 0.69× at −38% peak memory, `tp2` 0.58×.
- Trained an 11M GPT from scratch on TinyStories (val loss 1.8421, 24.6M tokens, 451 s on a 4 GB laptop GPU) and LoRA-fine-tuned SmolLM2-135M on Dolly-15k (held-out loss 2.2619 → 2.0847, 3.5% trainable params).
- Built KV-cached inference + FastAPI OpenAI-style serving with SSE streaming; benchmarked p50/p10–p90 step time, tokens/s and memory across dtypes/batches and measured KV-cache speedups.

## Pending bullet — add ONLY after running notebook 02 (Megatron-Core comparison)

Template (fill with the actual measured numbers; do not invent):

- "Benchmarked ForgeLM against **NVIDIA Megatron-Core 0.21.0** on the identical GPT shape and 2× T4 (local spec, no Transformer Engine): ForgeLM **&lt;X&gt; ms** vs Megatron-Core **&lt;Y&gt; ms** per step for DDP=2 / TP=2 / PP=2."

## LinkedIn / portfolio blurb

> I built **ForgeLM**, a distributed LLM training stack in pure PyTorch, to understand Megatron-LM from the inside: tensor-parallel linear layers, GPipe and 1F1B pipeline schedules with explicit backward, DDP/FSDP2 data parallelism, consolidated checkpoint resharding across TP/PP layouts, and an OpenAI-style inference server — all verified against single-process references with multi-process tests. I trained an 11M GPT from scratch and LoRA-fine-tuned SmolLM2-135M on a 4 GB laptop GPU, and I ran the same distributed stack over NCCL on 2× T4 on Kaggle (`pp2` 1.64×, `ddp2` 1.39×, `fsdp2` 0.69× at lower memory, `tp2` 0.58× at 12.9M parameters), being explicit about what each setup can and cannot measure. Code, tests, benchmarks and an interview-style deep dive are in the repo.

## Skills/keywords this project legitimately supports

PyTorch, transformer training from scratch, RMSNorm/RoPE/SwiGLU/GQA, tensor parallelism, pipeline parallelism (GPipe, 1F1B), Megatron-LM design, Megatron-Core API, DDP, FSDP2, `torch.distributed` (NCCL/gloo), `torchrun`, mixed precision (bf16/fp16/autocast/GradScaler), gradient accumulation, gradient clipping, checkpointing/resume, LoRA/PEFT, Hugging Face transformers/datasets, held-out evaluation, perplexity, KV cache, decoding strategies, FastAPI, SSE streaming, pytest, ruff, mypy, reproducibility/fingerprinting, CPU/GPU benchmarking, MFU/tokens-per-second analysis.

## Honest framing tips

- Say "Megatron-style" or "implements the Megatron-LM mechanisms", not "Megatron-LM" — it is an independent re-implementation.
- Quote the NCCL numbers as one 2× T4 Kaggle session at 12.9M params / fp16 / 40 steps (`pp2_gpipe` 12 steps); do not generalise them to larger models, more GPUs or NVLink. Say that the oversubscribed 2D/3D cases (`tp2pp2`, `tp2pp2dp2`) exited 1 on the 2-GPU node and that 3D is proven functionally on 8 CPU/`gloo` processes, not on NCCL.
- Quote the SFT eval as "32-example held-out sanity check", not a benchmark win.
- Quote the CPU DDP 5.01× with the one-line explanation (thread oversubscription at world=1 on a 1.8M model), never as a GPU scaling claim.
- Quote GPU benchmark rows together with the power-state caveat (60 W vs 25 W vendor cap on the laptop).
