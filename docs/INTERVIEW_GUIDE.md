# Interview Guide — ForgeLM

How to talk about this project for a **Senior LLM Engineer** screen that asks for: PyTorch transformer training, Megatron-LM / Megatron-Core, distributed multi-GPU training, fine-tuning, evaluation and serving.

Rule #1: **never claim a number you cannot point to in `benchmarks/results/` or `runs/`, and mark anything not yet measured as pending.** Both the 2× T4 NCCL results for ForgeLM (`benchmarks/results/kaggle_parallel*.{json,md}`) and the Megatron-Core 0.21.0 comparison (`benchmarks/results/megatron_core/*.json`) are measured and committed; 2D/3D NCCL throughput and the Docker build remain pending/unverified. Interviewers respect "here is what I measured, here are the caveats, and here is what my hardware couldn't measure" far more than vague scale claims.

---

## 1. Screening questions → evidence map

| Likely requirement | Where it is in ForgeLM | Proof you can show |
|---|---|---|
| Trained/fine-tuned transformers with PyTorch | From-scratch GPT trainer (`models/`, `training/trainer.py`) + explicit LoRA SFT loop (`sft/train_sft.py`) | 11M GPT trained 6,000 steps on TinyStories, best val loss 1.8421 in 451 s; SmolLM2-135M LoRA on Dolly-15k, held-out loss 2.2619 → 2.0847 |
| Megatron-LM / Megatron-Core hands-on | Megatron-style TP layers, pipeline schedules, rank layout, consolidated checkpointing in `parallel/`; measured comparison `benchmarks/bench_megatron_core.py` + notebook 02 (`benchmarks/results/megatron_core/*.json`) | Walk through `ColumnParallelLinear`/`RowParallelLinear`/`VocabParallelEmbedding`, `GPipeSchedule`/`OneForwardOneBackwardSchedule`, and how ForgeLM maps to Megatron-Core APIs (`initialize_model_parallel`, `get_gpt_layer_local_spec`, `GPTModel`, `get_forward_backward_func`, `model_parallel_cuda_manual_seed`); quote the measured comparison (MC `ddp2` 1.60× vs ForgeLM 1.39×, ForgeLM `pp2` 1.64× vs MC 1.36×) with the local-spec kernel caveat |
| Distributed multi-GPU training | DDP, FSDP2 `fully_shard`, TP, PP, GPipe/1F1B, 3D composition, manual pipeline-DP | **Kaggle 2× T4 over NCCL** (`benchmarks/results/kaggle_parallel*`): `ddp2` 1.39×, `pp2` 1F1B 1.64×, `pp2_gpipe` 1.59×, `fsdp2` 0.69× at −38% peak memory, `tp2` 0.58×; local CPU/gloo tests with numeric parity (TP=2, PP=2 both schedules, DDP=2 vs FSDP2=2), `torchrun` CPU scaling world 1/2/4, 8-process TP2×PP2×DP2 smoke |
| Fine-tuning | LoRA SFT with response-only loss, cosine LR, best-adapter selection, merged export, held-out eval script | `runs/sft_smollm2_lora/` + `benchmarks/results/sft_eval.md` |
| Evaluation | Held-out CE/perplexity before/after adapter, trainer eval averaged across DP ranks, parity tests | `benchmarks/eval_sft.py`, `evaluate()`, `tests/test_distributed.py` |
| Serving | FastAPI OpenAI-style `/v1/completions` with SSE streaming, KV-cached generation, metrics, auth; plus **ForgeLM Studio** browser UI (`forgelm-serve --studio`) for prompting, config validation, live training and benchmark tables | `serve/app.py`, `serve/web.py`, `serve/studio.py`, `serve/static/`; 12 server tests in `tests/test_inference_serve.py` and 8 Studio tests in `tests/test_studio.py` |
| Production engineering | pydantic config validation + fingerprints, resumable checkpoints (DCP for FSDP2), structured metrics, ruff/mypy clean, 55 tests, CI, Dockerfile | `pytest -q`, `mypy`, `ruff check`, `docs/ARCHITECTURE.md` |

---

## 2. The 2-minute pitch

> "I built ForgeLM, a pure-PyTorch distributed LLM training stack, to make sure I can implement the mechanisms Megatron-LM and Megatron-Core expose as APIs, not just call them.
>
> The model is a Llama-style GPT — RMSNorm, RoPE, SwiGLU, GQA — and every linear layer is tensor-parallel aware: column-parallel layers keep the output sharded, row-parallel layers all-reduce in forward, and autograd regions insert the backward all-reduce, following Megatron's design. For pipeline parallelism I implemented both GPipe and 1F1B schedules with explicit backward and async point-to-point sends between stages; the loss lives on the last stage and is broadcast to the pipeline group. Data parallelism is PyTorch DDP, FSDP2 via `fully_shard`, or manual gradient all-reduce when pipeline parallelism is active.
>
> The important part is correctness: multi-process gloo tests load the same weights into TP=2 and compare logits, loss and every gradient to a single-process reference, and compare GPipe and 1F1B gradients the same way; DDP=2 vs FSDP2=2 match train loss, eval loss and exported weights. I also ran an 8-process CPU smoke of TP×PP×DP = 2×2×2 and real `torchrun` DDP scaling on 1, 2 and 4 processes.
>
> On the training side, I trained an 11M GPT from scratch on TinyStories on a 4 GB laptop GPU — val loss 1.84, coherent samples — and did LoRA SFT of SmolLM2-135M on Dolly-15k with a held-out eval script: loss 2.26 → 2.08. For inference, I compared KV-cached and uncached decoding and found the cache is neutral for tiny contexts but 1.5× to 2.9× faster for a 79M model at 256+256 tokens.
>
> On Kaggle's free 2× T4 session I ran the same 12.9M GPT over NCCL: DDP=2 reached 1.39× over a single GPU, pipeline parallelism 1.64× with 1F1B — right at the 1.6× ideal once you account for the 20% bubble — and 1.59× with GPipe at higher activation memory. FSDP2 was 0.69× in speed but used 38% less peak memory than DDP, and TP=2 was 0.58× because a 12.9M-parameter model is far too small to hide per-layer all-reduce latency. The oversubscribed 4- and 8-rank 2D/3D cases did not complete on two GPUs, so I don't quote NCCL 2D/3D throughput; 3D is proven functionally by an 8-process CPU/gloo smoke test. I also ran NVIDIA Megatron-Core 0.21.0 on the same shape with its plain-PyTorch local spec: Megatron-Core scaled better on DDP (1.60× vs 1.39×) and was faster on TP=2 (106.7 vs 109.2 ms), while ForgeLM scaled better on PP (1.64× vs 1.36×) and was faster per step on single/DDP/PP — with the important caveat that the local spec uses eager attention while ForgeLM uses SDPA, so this is a scaling and memory comparison, not a kernel-for-kernel production-speed verdict."

---

## 3. Questions you will get, with crisp answers

### Tensor parallelism

**Q: How does a row-parallel layer work and where does the all-reduce go?**
`y = x W^T` with `W` split along the input dimension; each rank computes a partial sum from its slice of `x` and its slice of `W`, then we all-reduce SUM. The all-reduce is in forward, *inside* the autograd graph — backward just routes the identical upstream gradient to every rank. The column-parallel layer's input is "copy-to-TP-region": identity in forward, all-reduce in backward, because after the row-parallel layer's transpose-equivalent the gradient for the column layer's output is partial per rank.

**Q: Why is the vocabulary embedding sharded and how is the loss computed?**
`VocabParallelEmbedding` pads vocab to a multiple of `tp_size`, each rank looks up only tokens in its slice (masking out-of-range ids to zero), and an all-reduce SUM reconstructs the full hidden state. For the LM head, `compute_logits` all-gathers the logits across TP ranks (`_GatherFromTPRegion`, which slices gradients on backward) and computes fp32 cross-entropy on the full logits. That's simpler than Megatron's vocab-parallel cross-entropy, which avoids materialising full logits; I'd switch to that for large vocabularies to save memory.

**Q: What does TP cost in communication?**
Per layer, two all-reduces of `[B·S, d_model]` in forward (after `o_proj` and `down_proj`) and two gradient all-reduces in backward. Ring all-reduce costs `2(P−1)/P·N` bytes per rank per all-reduce. Because it happens in every layer, TP wants NVLink; that's why TP ranks are the fastest-varying rank coordinate. No sequence parallelism in ForgeLM: activations between layers are replicated, which costs memory for large `B·S`.

**Q: Why require `n_kv_heads % tp_size == 0`?**
GQA heads are split, not replicated. With 6 query heads and 2 KV heads you can run TP=2 but not TP=4 unless you replicate KV heads across ranks like Megatron does. I reject it in config validation instead of silently replicating.

### Pipeline parallelism

**Q: Walk me through 1F1B.**
Warm-up: stage `s` does `min(P − s − 1, M)` forward passes. Steady state: for each remaining microbatch, one forward and the backward of the oldest in-flight microbatch. Cooldown: backward for the remaining in-flight ones. On a middle stage the backward needs `grad_hidden` from the next stage: we call `torch.autograd.backward(hidden, grad_tensors=grad_hidden)` rather than `.backward()` on the loss, because the local graph has no loss. Then send `input_leaf.grad` to the previous stage. The last stage computes the loss, scales it by `1/M` and calls backward.

**Q: Why async `isend`/`irecv` instead of `send`/`recv`?**
In 1F1B both directions are active at once: stage 0 is sending activation for microbatch 1 while stage 1 is sending the gradient for microbatch 0. With blocking sends you can deadlock on two-sided rendezvous. Async sends with a bounded pending list and a `wait()` flush in a `finally` avoid that. Communication runs on the same stream for now; real Megatron overlaps p2p with compute via separate streams.

**Q: Why do you need `tie_embeddings=False` for PP?**
The embedding is on stage 0 and the output head is on the last stage; sharing the weight would require synchronising a parameter across different ranks. Megatron also requires untied embeddings with PP.

**Q: GPipe vs 1F1B?**
GPipe does all M forwards then all M backwards — simple, but peak activation memory is O(M × micro-batch) and the bubble is `(P−1)/(M+P−1)`. 1F1B caps in-flight activations at `P` per stage. For the Kaggle bench with P=2 and M=4 the ideal bubble is 20%, so the ideal speedup is 2 × 0.8 = 1.6×, not 2× — and that's what we measured: 1.64× for 1F1B and 1.59× for GPipe, with GPipe using more peak memory (0.284 vs 0.223 GB).

**Q: Why manual DP all-reduce with PP instead of DDP?**
DDP relies on `DDP.forward` to trigger the reducer; pipeline stages bypass `forward()` and call `embed/forward_layers/compute_logits` directly, so DDP would never see the backward hooks. I therefore unwrap, broadcast weights from DP rank 0 within each `(pp_rank, tp_rank)` group at start-up, and all-reduce parameter gradients after the pipeline step.

**Q: Why static loss scaling for fp16 pipelines?**
The non-pipeline path uses `GradScaler`, but the pipeline schedule calls `torch.autograd.backward` explicitly, which doesn't go through the scaler. I multiply the loss by 256, then divide gradients by 256 before clipping. The next step would be dynamic scaling: detect inf/nan gradients and adjust.

**Q: How do you log loss on rank 0 when only the last stage has it?**
`_broadcast_loss` broadcasts a float32 scalar from the last stage of each pipeline replica over `pp_group`, so `run_step` returns a real loss on every rank. An earlier GPipe smoke log shows `0.0`/null losses from before that fix — I kept the log, and the parity test covers both schedules.

### Data parallelism / FSDP2

**Q: DDP vs FSDP2 — when do you use which?**
DDP replicates parameters, gradients and optimizer state; all-reduces gradients. FSDP2 (`fully_shard`) shards parameters, gradients and optimizer state across the DP group (ZeRO-3 style), all-gathering one block at a time. FSDP2 lets you train models that don't fit in a single GPU's memory at the cost of extra communication. In ForgeLM, FSDP2 is limited to `tp_size == 1` and not combined with PP; checkpoints go through `torch.distributed.checkpoint` with a consolidated rank-0 export for inference.

**Q: How does gradient clipping work with sharded gradients?**
The global L2 norm is the sum of squared local shard norms. For FSDP2 the gradients are DTensors: `grad_norm_and_clip` takes `.to_local()`, sums squares in fp64, all-reduces the scalar over the DP group, then clips local shards by the global coefficient. For TP the same reduces over `tp_group`; plain DDP already averaged/all-reduced gradients.

**Q: What did the DDP vs FSDP2 test actually prove?**
`test_ddp_and_fsdp2_match_end_to_end` trains 3 steps with identical seed/data under DDP=2 and FSDP2=2 and asserts train loss, grad norm and eval loss agree to ~1e-5 and exported weights to 2e-5, plus both checkpoint formats exist. That catches the subtle bugs — double-scaling under grad accumulation, wrong grad-norm reduction, or rank-0-only exports that silently contain zeros.

### Megatron-Core comparison

**Q: How does ForgeLM compare with Megatron-Core 0.21.0?**
Same 12.9M GPT shape (4 layers, hidden 512, 8/4 heads, SwiGLU 1408, vocab 1024, seq 256, micro-batch 4, global batch 16), same 2× T4 session, fp16 with fp32 master weights, AdamW lr 6e-4, grad clip 1.0, static loss scale ×256, 40 steps (32 timed). `benchmarks/bench_megatron_core.py` uses `GPTModel`, `get_gpt_layer_local_spec()`, `initialize_model_parallel` and `get_forward_backward_func()`, with `pre_process`/`post_process` from the pipeline stage and `parallel_output=True`. Measured medians (ForgeLM vs MC): `single` 63.58 vs 92.56 ms (MC 1.46× slower), `ddp2` 45.75 vs 58.02 ms (MC scales 1.60× vs ForgeLM 1.39×), `tp2` 109.23 vs 106.69 ms (MC scales 0.87× vs ForgeLM 0.58×), `pp2` 38.85 vs 67.98 ms (ForgeLM scales 1.64× vs MC 1.36×). MC peak memory was higher in every case (0.391/0.416/0.232/0.288 vs 0.349/0.397/0.212/0.223 GB). Caveats I state immediately: the local spec is plain PyTorch with eager bmm+softmax attention while ForgeLM uses `F.scaled_dot_product_attention` — no Transformer Engine or fused softmax — so per-step speed is not a pure kernel comparison; the benchmark data also differs (TinyShakespeare vs uniform random tokens, so losses are not comparable), and the TFLOP/s estimators differ (ForgeLM includes the attention term, MC uses plain 6·N·T). With TE/fused kernels Megatron-Core is the production-speed path; the fair comparison here is the scaling curves and memory.

### Correctness/testing

**Q: How do you know TP and PP are correct?**
`tests/test_distributed.py` spawns real processes. TP=2 loads the single-process state dict and compares logits (`atol=1e-5`), loss (`1e-5`) and every parameter gradient (`2e-5`). PP=2 runs both GPipe and 1F1B on the same microbatches and compares loss and all gradients to the single-process reference. Those tests caught real bugs during development (see the 1F1B send-order issue and the loss broadcast fix).

**Q: Did you actually run multi-GPU training?**
Yes — over **NCCL on Kaggle GPU T4 ×2** (2× Tesla T4, fp16, 12.9M model, 40 steps; raw JSON/MD in `benchmarks/results/kaggle_parallel*.{json,md}`): `single` 63.6 ms / 64.4k tok/s, `ddp2` 45.8 ms / 89.5k (1.39×, 0.397 GB peak), `fsdp2` 92.6 ms / 44.2k (0.69×, 0.246 GB), `tp2` 109.2 ms / 37.5k (0.58×, 0.212 GB), `pp2` 1F1B 38.9 ms / 105.4k (1.64×, 0.223 GB), `pp2_gpipe` 40.0 ms / 102.4k (1.59×, 0.284 GB, 12 steps). On my laptop I can't: one 4 GB RTX 3050 and NCCL is unavailable on Windows, so locally I have multi-process CPU/gloo (DDP, FSDP2, TP, PP, parity tests, 8-rank 3D smoke) plus single-GPU training. The oversubscribed `tp2pp2` (4 ranks) and `tp2pp2dp2` (8 ranks) cases exited 1 on the 2-GPU node; I don't claim NCCL throughput or NCCL-functional results for 2D/3D. In the same session I also ran the Megatron-Core 0.21.0 comparison on the same four cases (`benchmarks/results/megatron_core/*.json`; see the Megatron-Core comparison question for numbers and caveats).

**Q: Why was TP slower than one GPU and PP faster than DDP on 2× T4?**
The model is only 12.9M params. `tp2` (109 ms vs 63.6 ms single) does two all-reduce rounds per layer with small matrices — pure collective latency that the compute can't hide; that's the standard "TP wants large hidden sizes and NVLink" regime, and peak memory did drop to 0.212 GB. `pp2` (38.9 ms) splits layers across two stages: each stage does half the model and 1F1B overlaps the 4 micro-batches, with the 20% fill/drain bubble predicting 1.6×; measured 1.64×. `ddp2` (45.8 ms, 1.39×) still all-reduces ~26 MB of fp16 gradients per step over PCIe, which is large relative to a 45.8 ms step — I had guessed 1.6–1.9× and the measurement came in lower. `fsdp2` (92.6 ms) is 2.0× slower than DDP at this size because per-block all-gather/reduce-scatter dominates, but peak memory is 0.246 GB vs 0.397 GB (−38%): the memory-for-communication trade only wins when weights don't fit.

**Q: What's the resume-determinism test?**
It trains for N steps, interrupts, resumes from the saved checkpoint and compares the remaining metrics to an uninterrupted run with the same seed — catching bugs where step counters, LR schedule, RNG state or optimizer state are not restored properly.

### Model / training

**Q: Why RoPE split-half, and why precompute tables?**
Split-half matches Llama and Megatron Core (first half rotates with second half). Precomputing cos/sin up to `max_seq_len` saves recomputation and lets KV-cache decoding index by `start_pos`. I compute the rotation in fp32 and cast back for stability.

**Q: Why is `compute_loss` in fp32?**
Cross-entropy over a 4096+ vocab in bf16/fp16 loses precision in the log-softmax. Logits are cast to fp32 before `F.cross_entropy` and `ignore_index=-100` lets SFT-style masking work.

**Q: How do you handle checkpoint compatibility across TP/PP layouts?**
Each parameter has a shard spec: column → gather dim 0, row → gather dim 1, vocab → gather dim 0 and trim padding, replicated → copy. `consolidate_state_dict` gathers TP shards and merges PP stages with `all_gather_object`; `load_consolidated_state_dict` does the inverse chunking with zero-padded vocab. That's why a TP=1 checkpoint can be loaded into TP=2 (used by the tests) and why the exported `model.pt` is single-process loadable.

### Fine-tuning / eval / serving

**Q: Describe the LoRA SFT setup and what the numbers mean.**
SmolLM2-135M-Instruct, Dolly-15k chat template, LoRA rank 16 / α 32 on all 7 projections (3.5% trainable), response-only loss mask, 200 steps at effective batch 16 (≈238k supervised tokens), bf16, 3.5 GB peak, 710 s. I hold out 100 examples from the train split and select the best adapter by eval loss: 2.0862 in bf16. The separate fp32 held-out script evaluates base vs adapter on the same 32 examples: 2.2619 → 2.0847, Δ −0.177. It's a sanity-scale experiment, not a benchmark; the split is small and comes from Dolly-15k train because the dataset has no test split.

**Q: Why did KV caching not speed up the tiny model?**
At prompt 32 + 128 new tokens, each step is dominated by Python/op-launch overhead; the cached path adds GQA `repeat_interleave`, cache writes and `torch.cat` per step. With a 78.7M model at prompt 256 + 256 tokens, cached decoding was 1.50× faster at batch 1 and 2.87× at batch 2 (uncached batch 2 is ~2× slower than batch 1 while cached stays flat). I kept both results because knowing when an optimisation doesn't pay off is part of the job.

**Q: What would you do to make the server production-ready?**
Already: pydantic validation, prompt-length limits returning 400/422, thread-safe single-model engine, SSE streaming, stop strings, optional bearer auth, Prometheus counters, request IDs. Next: continuous batching / paged KV cache, multiple model replicas behind a queue, timeouts/cancellation, structured logs, load-test numbers (locust/k6), health/readiness split, Triton/vLLM comparison.

### Scaling / judgment

**Q: You have 64 GPUs for a week — how do you train a model?**
First measure per-step time and memory at small scale to fit a throughput model; choose TP within a node (NVLink), PP across nodes if needed, FSDP/ZeRO across the rest; DP outermost. Estimate compute budget from `6ND` + attention, pick model size vs tokens (Chinchilla-style), then tensorboard the loss vs tokens and watch grad norms for instability. In ForgeLM terms: I'd add sequence parallelism, interleaved 1F1B (virtual stages) to shrink the bubble, DDP over pipeline replicas instead of manual all-reduce once I fix the DDP-hook issue, and TF32/bf16 defaults.

**Q: What's the weakest part of this project?**
Performance. It's pure PyTorch eager — no FlashAttention/TE kernels, no async TP overlap, no interleaved PP, full logits materialised, no distributed optimizer outside FSDP2. It's a correctness-first reference implementation. Also the NCCL evidence is a single 2× T4 Kaggle session with a 12.9M fp16 model (2D/3D oversubscribed runs didn't complete on 2 GPUs), the Megatron-Core comparison covers only `single`/`ddp2`/`tp2`/`pp2` with the plain-PyTorch local spec (eager attention vs ForgeLM's SDPA, different training data, no TE/fused kernels), the Dockerfile is unbuilt locally (though GitHub Actions CI passes), and the CPU DDP super-linear result is an artefact of thread oversubscription on a tiny model, not a scaling claim.

---

## 4. Live demo script (5–7 minutes)

1. `pytest -q` → 55 passed, mention the multi-process parity tests (`-k distributed -v` if time) and the Studio tests (a real tiny training subprocess).
2. Show `docs/PARALLELISM.md` rank grid; run the 8-rank CPU smoke live:
   `torchrun --standalone --nproc_per_node=8 -m forgelm.train --config configs/tiny_cpu_ddp.yaml --set parallel.tensor_parallel_size=2 --set parallel.pipeline_parallel_size=2 --set model.tie_embeddings=false --set train.max_steps=3 --set train.output_dir=runs/demo_3d` (takes ~15 s on the laptop; `CUDA_VISIBLE_DEVICES=''` on Windows).
3. `forgelm-serve --studio --device auto --port 8000` and open `http://localhost:8000`: prompt the auto-loaded 11M checkpoint in Playground with streaming, then show Configure & Train validating a config (including a deliberate invalid field) and launch/stop a short run; mention that training is single-process subprocess by design and distributed runs use `torchrun`.
4. `forgelm-serve --model runs/tiny_gpu/model --device cpu --port 8000` then `curl` `/v1/completions` with `"stream": true` — show the SSE output and `/metrics`.
5. Open `benchmarks/results/cpu_ddp_scaling.md`, `sft_eval.md`, `gpu_inference_medium.md` and explain the caveats (thread oversubscription, 32-example eval, 25 W power cap).
6. Open `benchmarks/results/kaggle_parallel.md` and walk through the 2× T4 NCCL table: `pp2` 1.64× ≈ the 1.6× ideal for a 20% bubble (and 3% faster than GPipe at lower memory), `ddp2` 1.39×, `fsdp2` 0.69× at 38% less peak memory, `tp2` 0.58× latency-bound; explain why the oversubscribed 2D/3D rows failed on 2 GPUs.
7. Open `docs/BENCHMARKS.md` §7.2 (raw files `benchmarks/results/megatron_core/*.json`) and walk through the Megatron-Core 0.21.0 comparison: MC `ddp2` scales 1.60× vs ForgeLM 1.39×, ForgeLM `pp2` scales 1.64× vs MC 1.36×, MC `tp2` 0.87× vs ForgeLM 0.58×, MC peak memory higher everywhere — and lead with the caveat that the local spec uses eager attention vs ForgeLM's SDPA (no TE/fused kernels) and the training data differs, so it is a scaling/memory comparison, not a production-speed verdict.

---

## 5. Vocabulary you should be able to define on the spot

TP / column- vs row-parallel / all-reduce volume / sequence parallelism / KV-head replication / PP warm-up-cooldown / 1F1B vs GPipe / pipeline bubble `(P−1)/(M+P−1)` / virtual pipeline stages / micro-batch vs global batch / gradient accumulation / DDP bucket / `no_sync` / FSDP2 `fully_shard` / DTensor / ZeRO-3 / DCP / consolidated checkpoint / shard spec / RoPE split-half / GQA / SwiGLU / RMSNorm / pre-norm / KV cache / prefill vs decode / SSE / grad norm clipping / loss scaling (static vs dynamic) / MFU / tokens/s vs TFLOP/s (`6·N·T` approximation) / p50–p90 latency.
