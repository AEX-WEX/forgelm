# CPU data-parallel scaling (gloo, `torchrun`)

- Generated: 2026-12-22T08:24:07.819562+00:00
- Host: A-K-C — 20 logical CPUs, 14 physical cores, torch 2.16.0+cu132
- Config: `configs/tiny_cpu_ddp.yaml` — 1,771,200 params, global batch 16 × seq 128 = 2048 tokens/step, fp32
- Steps: 12 measured per world size (2 warm-up steps dropped from timing)

| world size | threads/rank | grad-accum | tokens/step | median step ms | min–max ms | tokens/s | speedup vs 1 proc | scaling efficiency | train loss first → last |
|---:|---:|---:|---:|---:|---|---:|---:|---:|---|
| 1 | 14 | 4 | 2048 | 1162.7 | 981.5–1680.7 | 1,761 | 1.00× | 100.0% | 6.9723 → 6.2156 |
| 2 | 7 | 2 | 2048 | 887.7 | 706.4–1704.5 | 2,307 | 1.31× | 65.5% | 6.9651 → 6.2015 |
| 4 | 3 | 1 | 2048 | 232.3 | 188.9–329.6 | 8,817 | 5.01× | 125.1% | 6.9547 → 6.2241 |

Notes:

- The model is tiny (1.8M params) and step time on CPU is dominated by Python/optimizer overhead and memory bandwidth,
  so scaling efficiency is bounded by more than FLOPs. The benchmark is a *correctness-of-plumbing* and
  *relative throughput* check that real multi-process DDP runs, not a claim about GPU scaling.
- `OMP_NUM_THREADS` is divided evenly across ranks (parent default threads // world size) to avoid oversubscription.
- Grad-accum drops (4 → 2 → 1) as world size grows so every world size processes the identical global batch per step.
  At world=1 each process runs 4 microbatches sequentially with 14 intra-op threads; for tiny matrices that much
  intra-op parallelism is inefficient, so super-linear speedups (>100% efficiency) are possible at fixed global batch.
