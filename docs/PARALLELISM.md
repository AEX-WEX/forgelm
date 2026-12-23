# Parallelism in ForgeLM

ForgeLM implements the three Megatron-LM parallelism axes from scratch in pure PyTorch and lets them compose:

- **TP** — tensor parallelism (intra-layer weight sharding)
- **PP** — pipeline parallelism (inter-layer stage sharding, GPipe and 1F1B schedules)
- **DP** — data parallelism (PyTorch DDP or FSDP2 `fully_shard`, or manual all-reduce when combined with PP)

This document explains the mechanics and the reasoning behind each design choice. Everything here is implemented in `src/forgelm/parallel/` and exercised by `tests/test_distributed.py`, plus the measured 2× T4 NCCL benchmark in `docs/BENCHMARKS.md` §7.

---

## 1. Process grid and rank layout

`parallel/mappings.py` fixes one convention:

```
rank = dp_rank * (pp_size * tp_size) + pp_rank * tp_size + tp_rank
```

TP ranks are adjacent (they communicate most frequently, twice per transformer layer, so they should be on the same NVLink/PCIe island). Pipeline stages of one replica are adjacent, and DP replicas are the outermost dimension.

Example for `world_size=8`, `tp=2`, `pp=2`, `dp=2`:

| rank | dp | pp | tp |
|---:|---:|---:|---:|
| 0 | 0 | 0 | 0 |
| 1 | 0 | 0 | 1 |
| 2 | 0 | 1 | 0 |
| 3 | 0 | 1 | 1 |
| 4 | 1 | 0 | 0 |
| 5 | 1 | 0 | 1 |
| 6 | 1 | 1 | 0 |
| 7 | 1 | 1 | 1 |

`build_parallel_groups(world_size, rank, tp_size, pp_size, backend)` creates four sets of process groups:

- `tp_group`: ranks that share `(dp_rank, pp_rank)` — all-gather/all-reduce within a layer.
- `pp_group`: ranks that share `(dp_rank, tp_rank)` across stages — point-to-point activations/gradients and loss broadcast.
- `dp_group`: ranks that share `(pp_rank, tp_rank)` across replicas — gradient all-reduce (DDP/FSDP2) or manual all-reduce (PP), plus the startup weight broadcast between replicas from DP rank 0.

Key implementation detail: `dist.new_group` is a collective, so every rank must call it the same number of times in the same order. The function iterates the full grid in a fixed order and uses `None` for size-1 groups (PyTorch supports `group=None` meaning "world" only for the default group, so ForgeLM treats `None` as "no communication needed" and guards every collective call). The multi-process tests in `tests/test_distributed.py` exercise the mapping and group construction for TP=2, PP=2 and DP=2.

---

## 2. Tensor parallelism (`parallel/layers.py`)

### 2.1 Layer primitives

| Layer | Weight shape on rank `r` of `P` | Forward | Backward |
|---|---|---|---|
| `ColumnParallelLinear(in, out)` | `[out/P, in]` | local `F.linear`, output stays sharded | autograd sends grad to local weight; an all-reduce of the *input gradient* is inserted by `copy_to_tp_region` |
| `RowParallelLinear(in, out)` | `[out, in/P]` | local `F.linear` on the sharded input, then **all-reduce (SUM)** | all-reduce is inside the autograd graph, so backward is a pure local matmul |
| `VocabParallelEmbedding(V, d)` | `[ceil(V/P)*P/P, d]` (vocab padded to a multiple of `P`) | each rank embeds tokens in its vocab slice, masks out-of-range ids, **all-reduce (SUM)** | gradients for tokens in the slice accumulate; all-reduce backward is identity (each rank uses the same upstream grad) |

The autograd tricks are the standard Megatron ones:

- `copy_to_tp_region(x, group)` is an identity in forward and all-reduces the gradient in backward. In a column-parallel → row-parallel MLP (`down(silu(gate(x)) * up(x))`), the gradient of the column-parallel output is only partial on each rank, so it is summed across TP ranks before it reaches the input. Putting the all-reduce in `copy_to_tp_region` rather than in the column layer itself keeps the forward pass free of communication for the columns.
- `reduce_from_tp_region(x, group)` is `_all_reduce` in forward (inside the graph, so backward just routes the gradient to all ranks, which all hold the same upstream gradient).
- `gather_from_tp_region(x, group, dim)` all-gathers along a dimension in forward and slices the gradient in backward; used for the LM head when full logits are needed.

### 2.2 Transformer with TP

Inside `TransformerBlock`:

```
x ── RMSNorm ──► q_proj, k_proj, v_proj   (ColumnParallel, split heads across ranks)
                     │
                attention per rank: local_q_heads = n_heads/P, local_kv_heads = n_kv_heads/P
                     │
                o_proj (RowParallel, input_is_parallel=True)  ── all-reduce ──► residual
x ── RMSNorm ──► gate_proj, up_proj (ColumnParallel) ──► silu(gate)*up
                     │
                down_proj (RowParallel) ── all-reduce ──► residual
```

With `tp_size=P`, each rank stores `1/P` of the attention projections, `1/P` of the MLP, and `1/P` of the padded embedding table; layernorms and the final norm are replicated. The hidden state between layers is **not** sharded (no sequence parallelism in ForgeLM), which keeps the code simple at the cost of memory for activations.

**Communication cost.** Per transformer layer, per rank, there are two all-reduces of a `[B·S, d_model]` tensor (after `o_proj` and after `down_proj`) in forward, and two gradient all-reduces (at the inputs of `o_proj` and `down_proj`) in backward. For a ring all-reduce the per-rank volume of one all-reduce is `2·(P-1)/P·N` bytes; with fp16 activations that is `4·(P-1)/P·B·S·d_model` bytes per layer per direction. Because the all-reduces happen **inside** each layer, TP needs fast interconnect — it is an intra-node technique in practice (NVLink), which is exactly why TP ranks are the fastest-varying rank coordinate.

**Constraints and validation** (`config.py`):

- `d_model % tp_size == 0`, `n_heads % tp_size == 0`, `n_kv_heads % tp_size == 0`, `d_ff % tp_size == 0` (validated at model construction too).
- GQA KV heads are split, not replicated: `n_kv_heads` must be divisible by `tp_size`. Replicating KV heads (as Megatron allows) is not implemented; for `n_kv_heads < tp_size` ForgeLM rejects the config.
- `pp_size > 1` with TP works (the stage boundary sends the full `d_model` hidden state between pipeline ranks, i.e. it is re-gathered by the row-parallel output of the last layer in the stage).

**Checkpointing with TP.** Weights are stored sharded and never replicated. `module_shard_specs()` walks the model and tags each parameter as `column` (split dim 0), `row` (split dim 1), `vocab` (split dim 0, trim padding) or `replicated`. `consolidate_state_dict()` gathers the shards (allocating the full tensor on every rank in CPU memory), and `load_consolidated_state_dict()` chunks the full tensor back to the local rank (`full.chunk(tp_size, dim)[tp_rank]`, with zero-padding for vocab). This makes TP=1, TP=2, TP=4 checkpoints interchangeable.

**Evidence.** `tests/test_distributed.py::test_tensor_parallel_matches_single_process` loads one seeded state dict into a TP=2 model and asserts logits (`atol=1e-5`), loss (`abs=1e-5`) and **every parameter gradient** (`atol=2e-5`) match a single-process reference. `runs/smoke_tp2` is a 2-process CPU end-to-end training smoke.

---

## 3. Pipeline parallelism (`parallel/pipeline.py`)

### 3.1 Stage partition

`compute_stage_layer_bounds(n_layers, pp_size, pp_rank)` splits layers as evenly as possible across stages (remainder layers go to the earlier stages). The first stage owns `embedding + embed_dropout`, the last stage owns `final_layernorm + output_layer` and computes the loss. Layers live in `nn.ModuleDict` keyed by the **global** layer index, so a stage's state dict is a clean subset and merging stages is a key union with no renaming.

`pp_size > 1` requires `tie_embeddings=False` (first and last stages are different ranks, so a shared parameter is impossible without extra communication). Eval and training both go through the schedule: `run_forward_only` runs eval microbatches without grad and broadcasts the last stage's mean loss.

### 3.2 Activation and gradient flow

For each microbatch on a non-last stage:

1. forward: receive `x` from `prev_pp_global_rank` (or embed `input_ids` on stage 0) → run local layers → `dist.isend(hidden.detach(), next_rank)`.
2. the local `hidden` tensor stays in the autograd graph with its upstream from the next stage missing;
3. backward: receive `grad_hidden` from the next stage → `torch.autograd.backward(hidden, grad_hidden)` → send `input_leaf.grad` to the previous stage (except on stage 0).

On the last stage: run layers → compute logits + CE loss → `(loss * (1/M) * backward_scale).backward()` → send `input_leaf.grad` to the previous stage.

Communication uses `dist.isend`/`irecv` over `pp_group` with a bounded queue of pending sends (`_pending_sends`, flushed every 16 sends and in a `finally` block). Blocking `send` would deadlock in 1F1B (stage 0 sends activation for mb1 while stage 1 sends gradient for mb0); async sends let both sides progress. Communication tensors are created in `comm_dtype` (the model's compute dtype) on the right device.

**Loss broadcast.** The loss only exists on the last stage. `_broadcast_loss()` broadcasts a float32 scalar from `global_rank - pp_rank*tp_size + (pp_size-1)*tp_size` (the last stage of this rank's pipeline replica) over `pp_group`, so `run_step` returns a valid float on every stage and logging/metrics work on rank 0. For TP > 1 inside a stage the scalar is identical on all TP ranks of the last stage because logits are gathered before the loss (see §2).

**Numerical correctness.** The loss is divided by the number of microbatches `M` (mean over microbatches; the trainer's "global batch" is `M × micro_batch × dp`), so gradient magnitudes match a single-process run with the same global batch. `tests/test_distributed.py::test_pipeline_parallel_matches_single_process` compares PP=2 under **both** schedules against a single-process reference on identical microbatches (loss and every gradient, tolerances ~1e-5/2e-5).

### 3.3 Schedules

**GPipe** (`GPipeSchedule`): all `M` forwards, then all `M` backwards in reverse order. Simple, maximal bubble, activation memory grows linearly with `M`.

**1F1B** (`OneForwardOneBackwardSchedule`, non-interleaved): with `P` stages and `M` microbatches on stage `s`:

- warm-up: `min(P - s - 1, M)` forwards;
- steady state: for each remaining microbatch, one forward and the backward of the oldest in-flight microbatch;
- cooldown: backwards of the remaining in-flight microbatches.

In steady state each stage holds at most `P` in-flight activations instead of `M`, which is the whole point of 1F1B when `M >> P`. ForgeLM stores per-microbatch `_ForwardState` in a dict/list and pops them as they are consumed.

**Bubble fraction.** For `P` stages and `M` microbatches with balanced stages, the ideal bubble is `(P-1)/(M+P-1)`. For the Kaggle bench (`pp=2`, global batch 16, micro-batch 4 → `M=4`): `(2-1)/(4+2-1) = 20%` of step time is fill/drain, so the ideal speedup is `2 × 0.8 = 1.6×` rather than 2×; measured on 2× T4: `pp2` 1.64× (1F1B) and `pp2_gpipe` 1.59× (GPipe, 12 steps). GPipe has the same ideal bubble but larger activation memory and less overlap in practice — on 2× T4 it was ~3% slower (40.0 vs 38.9 ms) at higher peak memory (0.284 vs 0.223 GB).

**Config guard.** `pipeline_schedule=gpipe` with `tp_size > 4` is rejected because GPipe keeps all `M` microbatches' activations alive.

### 3.4 Pipeline × data parallel

DDP cannot wrap a pipeline stage: pipeline stages call `model.embed()/forward_layers()/compute_logits()` directly, bypassing `DDP.forward`, so DDP's reducer would never see the backward hooks it needs. ForgeLM therefore:

- returns the model unwrapped from `wrap_data_parallel` when `pp_size > 1`;
- broadcasts every parameter from DP replica 0 to the other replicas inside each `dp_group` at start-up (`broadcast_manual_dp_params`, source = rank with `dp_rank=0` at the same `(pp_rank, tp_rank)`) so replicas start identical;
- after `pipeline.run_step()`, all-reduces every parameter gradient (SUM, since each DP replica processes different data and the loss is already averaged per replica) over `dp_group` in the trainer (`manual_dp`);
- FSDP2 with PP is rejected for the same reason (config validation / `wrap_data_parallel`).

### 3.5 fp16 pipelining

T4-class GPUs have no bf16. The trainer uses a `GradScaler` for the non-pipelined path, but the explicit pipeline backward does not use the scaler. Instead ForgeLM uses **static loss scaling**: `backward_scale = 256.0` multiplies the loss before backward so small fp16 gradients don't underflow; after the pipeline step the trainer divides every gradient by 256 before gradient clipping and the optimizer step. (Dynamic loss scaling for pipelines is a natural next step: check for inf/nan grads and adjust the scale.)

---

## 4. Data parallelism (`parallel/data_parallel.py`)

### 4.1 DDP

- `DistributedDataParallel(model, process_group=dp_group, broadcast_buffers=False, gradient_as_bucket_view=True, find_unused_parameters=False)`, with `device_ids=[local_rank]` on CUDA.
- Gradient accumulation: for all microbatches except the last, the trainer enters `model.no_sync()` so DDP skips the gradient all-reduce; gradients are scaled by `1/grad_accum` at loss time so the accumulated gradient equals the mean over microbatches.
- Weight decay is applied only to parameters with `ndim >= 2` (matrices/embeddings), the usual GPT convention.

### 4.2 FSDP2 (`fully_shard`)

FSDP2 is PyTorch's composable `fully_shard` API (the successor to FSDP1), giving ZeRO-3-style sharding of parameters, gradients and optimizer state:

- A 1-D `DeviceMesh` over `dp_group` is built once (`build_dp_device_mesh`).
- Every `TransformerBlock` is wrapped with `fully_shard(block, mesh, mp_policy, offload_policy)`, then the root model is wrapped. Wrapping per block lets FSDP2 all-gather one block's parameters at a time and free them after use.
- `MixedPrecisionPolicy(param_dtype=bf16|fp16, reduce_dtype=fp32)` when `fsdp_mixed_precision` is on and precision is bf16/fp16 on CUDA; optional `CPUOffloadPolicy`.
- Gradient accumulation: `set_fsdp_grad_sync(model, sync=is_last_mb, is_last_backward=is_last_mb)` turns off reduce-scatter for non-final microbatches.
- Gradients become `DTensor`s. `grad_norm_and_clip` detects DTensor grads, calls `.to_local()`, sums squared norms locally, all-reduces the scalar across `dp_group`, and clips the local shards by the global coefficient. This reproduces the global grad norm of an unsharded model.
- Checkpointing uses `torch.distributed.checkpoint` (`dcp.save/load` with `get_model_state_dict` / `get_optimizer_state_dict`), plus a consolidated rank-0 `model.pt` via `StateDictOptions(full_state_dict=True, cpu_offload=True)` for single-process inference.

**Constraints:** FSDP2 is allowed only with `tp_size == 1`; with `pp_size > 1` manual DP is used instead (see §3.4). `tests/test_distributed.py::test_ddp_and_fsdp2_match_end_to_end` runs DDP=2 and FSDP2=2 for 3 steps with the same seed/data and checks that train loss, grad norm, eval loss and final exported weights match (`atol≈1e-5..2e-5`), and that both resumable checkpoint formats exist.

### 4.3 Gradient clipping across TP

With TP > 1 each rank holds a disjoint shard of the parameters; the global L2 norm requires summing squared local norms across `tp_group` (`reduce_group=tp_group` in `grad_norm_and_clip`). FSDP2 uses `dp_group`; plain DDP needs no extra reduction because DDP already all-reduced the gradients. Norms are accumulated in float64.

---

## 5. Combining axes: 3D parallelism

All three axes compose in one job:

- **TP×DP** (e.g. TP=2, DP=2 on 4 ranks): stages are single-stage, FSDP2 rejected with TP, DDP wraps each TP group.
- **PP×DP** (e.g. PP=2, DP=2): manual DP all-reduce as in §3.4.
- **TP×PP** (e.g. TP=2, PP=2): each stage is TP-sharded, pipeline boundaries exchange full hidden states.
- **TP×PP×DP (2×2×2, 8 ranks)**: the trainer builds the schedule on each rank, wraps DDP on the 2-rank DP groups (each DP group is one (pp,tp) coordinate), and the pipeline groups are per DP replica.

The 8-rank CPU (`gloo`) smoke in `runs/smoke_3d_tp2_pp2_dp2` ran 3 steps with loss 6.9407 → 6.8595 → 6.8595 … (eval 6.7646) and all ranks completing; it is a correctness/plumbing check, not a throughput measurement (oversubscribed on 14 cores). On Kaggle 2× T4 the same layouts with 4 and 8 processes oversubscribing 2 GPUs (`tp2pp2`, `tp2pp2dp2`) **exited 1 before training** on 2026-12-22 (NCCL needs one rank per GPU per communicator; recorded as `failed (exit 1)` in `benchmarks/results/kaggle_parallel_extended.*`), so the 8-rank CPU smoke remains the 3D functional proof; on ≥4 / ≥8 GPUs the same `benchmarks/kaggle_parallel_bench.py` cases measure real 2D/3D throughput.

---

## 6. Comparison with Megatron-LM / Megatron-Core

| Concept | Megatron-LM / Core | ForgeLM | Same? |
|---|---|---|---|
| TP linear layers | `ColumnParallelLinear`, `RowParallelLinear`, `VocabParallelEmbedding`, fwd all-reduce / bwd all-reduce split | same primitives, `copy_to_tp_region` / `reduce_from_tp_region` autograd regions | yes (mechanics) |
| TP weight storage | sharded, no master copy | sharded, no master copy | yes |
| TP comm per layer | 2 all-reduces fwd + 2 bwd (without sequence parallelism) | same | yes |
| Sequence parallelism | optional (`sequence_parallel=True`) to shard activations/dropout | not implemented | no |
| TP overlap (async all-reduce) | overlap with compute / `--tp-comm-overlap` | synchronous all-reduce | no |
| GQA with TP | KV heads split or replicated | split only (`n_kv_heads % tp > 0` required) | partial |
| Pipeline schedules | GPipe, 1F1B, interleaved 1F1B, virtual pipeline stages | GPipe, 1F1B (non-interleaved) | partial |
| Pipeline comm | p2p sends with `batch_p2p_comm` coalescing | per-tensor async `isend`/`irecv` | mechanics same, no coalescing |
| Pipeline loss | loss on last stage; `loss_func` returns loss + metrics | CE on last stage; scalar broadcast to all stages for logging | equivalent |
| Pipeline + DP | DDP over pipeline replica groups | manual gradient all-reduce (no DDP wrapper) + weight broadcast | equivalent outcome |
| fp16 loss scaling | dynamic loss scaler (`DynamicScaler`) | dynamic scaler for non-PP; **static** scale 256 for PP | partial |
| SP/TP + FSDP | Megatron supports FSDP1/2 combinations with TP | FSDP2 only with TP=1, PP>1 uses manual DP | no |
| LM head | `ColumnParallelLinear` with `gather_output` / vocab-parallel CE for memory | `ColumnParallelLinear` + all-gather logits + full fp32 CE | ForgeLM materialises full logits (less memory-efficient) |
| Kernel fusion | fused bias-gelu, fused softmax, Transformer Engine, FlashAttention | plain PyTorch + `scaled_dot_product_attention` | no |
| Distributed optimizer | ZeRO-1-style sharded optimizer states across DP | DDP: full optimizer per rank; FSDP2: sharded via DCP | partial |
| FP8 / mixed precision | fp8, bf16, fp16 with Transformer Engine | fp32, bf16, fp16 autocast | no fp8 |

So ForgeLM is a faithful re-implementation of the **mechanics** (what gets sharded, which collectives happen where, how losses/gradients are combined) and deliberately not a performance competitor to Megatron-Core. `benchmarks/bench_megatron_core.py` makes the comparison concrete on the same 12.9M GPT shape with Megatron's local spec (no Transformer Engine), AdamW and static fp16 scaling — measured results are in `benchmarks/results/megatron_core/*.json` and `docs/BENCHMARKS.md` §7.2 (see `notebooks/kaggle/02_megatron_core_comparison.ipynb`).

---

## 7. Launch recipes

```bash
# Single process (GPU or CPU)
forgelm-train --config configs/tiny_gpu.yaml

# DDP on 2/4 CPU ranks via gloo
torchrun --standalone --nproc_per_node=2 -m forgelm.train --config configs/tiny_cpu_ddp.yaml
torchrun --standalone --nproc_per_node=4 -m forgelm.train --config configs/tiny_cpu_ddp.yaml

# FSDP2 on 2 ranks (CPU smoke or 2 GPUs with NCCL)
torchrun --standalone --nproc_per_node=2 -m forgelm.train --config configs/tiny_cpu_ddp.yaml \
  --set parallel.data_parallel_backend=fsdp2 --set train.max_steps=4 --set train.output_dir=runs/smoke_fsdp2

# TP=2 (CPU smoke or 2 GPUs)
torchrun --standalone --nproc_per_node=2 -m forgelm.train --config configs/tiny_cpu_ddp.yaml \
  --set parallel.tensor_parallel_size=2 --set train.max_steps=4 --set train.output_dir=runs/smoke_tp2

# PP=2 (requires untied embeddings), 1F1B default, GPipe via override
torchrun --standalone --nproc_per_node=2 -m forgelm.train --config configs/tiny_cpu_ddp.yaml \
  --set parallel.pipeline_parallel_size=2 --set model.tie_embeddings=false \
  --set train.max_steps=4 --set train.output_dir=runs/smoke_pp2
torchrun --standalone --nproc_per_node=2 -m forgelm.train --config configs/tiny_cpu_ddp.yaml \
  --set parallel.pipeline_parallel_size=2 --set model.tie_embeddings=false \
  --set parallel.pipeline_schedule=gpipe --set train.max_steps=4 --set train.output_dir=runs/smoke_pp2_gpipe

# TP=2 x PP=2 x DP=2 on 8 CPU ranks (set CUDA_VISIBLE_DEVICES='' on a GPU machine to force gloo)
torchrun --standalone --nproc_per_node=8 -m forgelm.train --config configs/tiny_cpu_ddp.yaml \
  --set parallel.tensor_parallel_size=2 --set parallel.pipeline_parallel_size=2 \
  --set model.tie_embeddings=false --set train.max_steps=3 --set train.output_dir=runs/smoke_3d_tp2_pp2_dp2

# Real multi-GPU runs: same commands on a machine with NCCL; on Kaggle use the notebooks.
```

`init_distributed` picks the backend from the device (`nccl` for CUDA, `gloo` for CPU), derives `world_size` from `RANK`/`WORLD_SIZE`/`LOCAL_RANK`, and sets `torch.cuda.set_device(local_rank)` on CUDA. On Windows `torch.distributed.is_nccl_available()` is `False`, so local multi-process runs are CPU/`gloo` only and GPU runs are single-process.
