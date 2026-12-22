# Single-device benchmark

- Generated: 2026-12-22T16:55:04.197668+00:00
- Device: NVIDIA GeForce RTX 3050 Laptop GPU (cuda; capability 8.6)
- Torch: 2.16.0+cu132 | CUDA: 13.2 | Python: 3.11.9 | OS: Windows-10-10.0.26300-SP0
- Model: `configs\tiny_gpu.yaml` — 11,015,040 parameters
- GPU power state at end of run: pstate P0, SM clock 1935 MHz, draw 57.4 W, power limit 60 W (default 60 W)

## Training step (fwd + bwd + AdamW, median of timed iterations)

| dtype | micro-batch | seq | tokens/step | step ms (median) | p10–p90 ms | tokens/s | TFLOP/s (est) | peak GB | status |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| fp32 | 1 | 256 | 256 | 99.4 | 85.0–110.7 | 2,577 | 0.17 | 0.21 | ok |
| fp32 | 4 | 256 | 1024 | 91.0 | 81.2–101.6 | 11,250 | 0.74 | 0.35 | ok |
| fp32 | 8 | 256 | 2048 | 85.8 | 75.5–91.3 | 23,874 | 1.58 | 0.56 | ok |
| fp32 | 16 | 256 | 4096 | 129.4 | 127.8–144.0 | 31,652 | 2.09 | 0.98 | ok |
| fp32 | 32 | 256 | 8192 | 239.1 | 237.7–239.8 | 34,266 | 2.27 | 1.84 | ok |
| fp32 | 64 | 256 | 16384 | 679.8 | 667.7–692.2 | 24,102 | 1.59 | 3.55 | ok |
| bf16 | 1 | 256 | 256 | 122.4 | 107.3–144.5 | 2,092 | 0.14 | 0.21 | ok |
| bf16 | 4 | 256 | 1024 | 117.1 | 102.5–131.8 | 8,745 | 0.58 | 0.31 | ok |
| bf16 | 8 | 256 | 2048 | 123.2 | 100.9–151.8 | 16,626 | 1.10 | 0.47 | ok |
| bf16 | 16 | 256 | 4096 | 103.7 | 97.3–115.8 | 39,487 | 2.61 | 0.79 | ok |
| bf16 | 32 | 256 | 8192 | 119.5 | 115.3–124.9 | 68,545 | 4.53 | 1.41 | ok |
| bf16 | 64 | 256 | 16384 | 213.1 | 212.3–215.1 | 76,872 | 5.08 | 2.67 | ok |
| fp16 | 1 | 256 | 256 | 112.7 | 104.2–129.8 | 2,272 | 0.15 | 0.21 | ok |
| fp16 | 4 | 256 | 1024 | 121.1 | 113.0–128.8 | 8,459 | 0.56 | 0.31 | ok |
| fp16 | 8 | 256 | 2048 | 115.1 | 105.6–126.9 | 17,792 | 1.18 | 0.47 | ok |
| fp16 | 16 | 256 | 4096 | 119.8 | 104.5–134.8 | 34,199 | 2.26 | 0.79 | ok |
| fp16 | 32 | 256 | 8192 | 126.3 | 121.8–134.2 | 64,858 | 4.29 | 1.41 | ok |
| fp16 | 64 | 256 | 16384 | 221.7 | 220.2–225.3 | 73,904 | 4.88 | 2.67 | ok |

## Greedy decoding: KV cache on vs off

| batch | prompt | new tokens | with cache: s | with cache: tok/s | no cache: s | no cache: tok/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 32 | 128 | 3.997 | 32 | 3.615 | 35 | 0.90x |
| 4 | 32 | 128 | 3.494 | 146 | 3.613 | 142 | 1.03x |
| 8 | 32 | 128 | 3.720 | 275 | 3.679 | 278 | 0.99x |

TFLOP/s is the standard `6 * N * T` estimate (fwd+bwd FLOPs for `N` parameters and `T` tokens); it
includes embedding/optimizer overhead only approximately and is meant for relative comparison.
