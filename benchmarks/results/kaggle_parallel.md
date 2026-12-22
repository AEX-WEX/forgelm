# Multi-GPU parallelism benchmark (Kaggle 2x T4 unless noted)

- Generated: 2026-12-22T18:01:29.922679+00:00
- GPUs: Tesla T4 (14.56 GB, sm_75), Tesla T4 (14.56 GB, sm_75)
- Torch: 2.11.0+cu130 | CUDA: 13.0 | Python: 3.13.16
- Config: `configs/kaggle/bench_base.yaml` — 12,849,664 params, global batch 16 × seq 256 = 4096 tokens/step, precision `fp16`
- Steps per case: 40 (first 20% dropped from timing)

| case | world | TP | PP | DP | backend | ranks/GPU | status | median step ms | tokens/s | TFLOP/s | peak GB | loss first → last | note |
|---|---:|---:|---:|---:|---|---:|---|---:|---:|---:|---:|---|---|
| single | 1 | 1 | 1 | 1 | ddp | 1 | ok | 63.6 | 64,425 | 5.37 | 0.35 | 6.9478 → 5.4122 | 1 GPU baseline |
| ddp2 | 2 | 1 | 1 | 2 | ddp | 1 | ok | 45.8 | 89,524 (1.39× vs single) | 7.46 | 0.40 | 6.947 → 5.4066 | DDP over 2 GPUs |
| fsdp2 | 2 | 1 | 1 | 2 | fsdp2 | 1 | ok | 92.6 | 44,238 (0.69× vs single) | 3.69 | 0.25 | 6.947 → 5.4085 | FSDP2 (fully_shard) over 2 GPUs |
| tp2 | 2 | 2 | 1 | 1 | ddp | 1 | ok | 109.2 | 37,499 (0.58× vs single) | 3.13 | 0.21 | 6.9447 → 5.4519 | tensor parallel, 2-way |
| pp2 | 2 | 1 | 2 | 1 | ddp | 1 | ok | 38.9 | 105,418 (1.64× vs single) | 8.79 | 0.22 | 6.9452 → 5.3292 | pipeline parallel, 2 stages (1F1B) |

Notes:

- TFLOP/s is the trainer's `6 * N * T / step_time` estimate (full model parameter count, not per-rank).
- `peak GB` is `torch.cuda.max_memory_allocated()` on rank 0 of the case (the first pipeline stage for `pp2`).
- Loss values differ slightly between layouts that re-shard initialization (TP/PP) because each rank draws
  its own initial weights; DDP vs FSDP2 share identical initialization and should match closely.
- Cases with more ranks than GPUs (`ranks/GPU > 1`) run the full communication code paths but are not valid
  throughput measurements; they exist to prove the 2D/3D code paths execute on real NCCL hardware.
