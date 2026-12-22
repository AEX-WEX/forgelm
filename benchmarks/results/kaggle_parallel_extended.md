# Multi-GPU parallelism benchmark (Kaggle 2x T4 unless noted)

- Generated: 2026-12-22T18:02:07.257767+00:00
- GPUs: Tesla T4 (14.56 GB, sm_75), Tesla T4 (14.56 GB, sm_75)
- Torch: 2.11.0+cu130 | CUDA: 13.0 | Python: 3.13.16
- Config: `configs/kaggle/bench_base.yaml` — 12,849,664 params, global batch 16 × seq 256 = 4096 tokens/step, precision `fp16`
- Steps per case: 12 (first 20% dropped from timing)

| case | world | TP | PP | DP | backend | ranks/GPU | status | median step ms | tokens/s | TFLOP/s | peak GB | loss first → last | note |
|---|---:|---:|---:|---:|---|---:|---|---:|---:|---:|---:|---|---|
| pp2_gpipe | 2 | 1 | 2 | 1 | ddp | 1 | ok | 40.0 | 102,358 | 8.54 | 0.28 | 6.9452 → 5.8533 | pipeline parallel, 2 stages (GPipe) |
| tp2pp2 | 4 | 2 | 2 | 1 | ddp | 2 | failed (exit 1) | — | — | — | — | — | functional only (GPUs oversubscribed); 2D TP x PP, 4 ranks |
| tp2pp2dp2 | 8 | 2 | 2 | 2 | ddp | 4 | failed (exit 1) | — | — | — | — | — | functional only (GPUs oversubscribed); 3D TP x PP x DP, 8 ranks |

Notes:

- TFLOP/s is the trainer's `6 * N * T / step_time` estimate (full model parameter count, not per-rank).
- `peak GB` is `torch.cuda.max_memory_allocated()` on rank 0 of the case (the first pipeline stage for `pp2`).
- Loss values differ slightly between layouts that re-shard initialization (TP/PP) because each rank draws
  its own initial weights; DDP vs FSDP2 share identical initialization and should match closely.
- Cases with more ranks than GPUs (`ranks/GPU > 1`) run the full communication code paths but are not valid
  throughput measurements; they exist to prove the 2D/3D code paths execute on real NCCL hardware.
