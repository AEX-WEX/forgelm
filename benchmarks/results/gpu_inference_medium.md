# Single-device benchmark

- Generated: 2026-12-22T15:22:35.560002+00:00
- Device: NVIDIA GeForce RTX 3050 Laptop GPU (cuda; capability 8.6)
- Torch: 2.16.0+cu132 | CUDA: 13.2 | Python: 3.11.9 | OS: Windows-10-10.0.26300-SP0
- Model: `configs\bench_inference_medium.yaml` — 78,662,400 parameters

## Training step (fwd + bwd + AdamW, median of timed iterations)

| dtype | micro-batch | seq | tokens/step | step ms (median) | p10–p90 ms | tokens/s | TFLOP/s (est) | peak GB | status |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|

## Greedy decoding: KV cache on vs off

| batch | prompt | new tokens | with cache: s | with cache: tok/s | no cache: s | no cache: tok/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 256 | 256 | 17.711 | 14 | 26.536 | 10 | 1.50x |
| 2 | 256 | 256 | 17.770 | 29 | 51.072 | 10 | 2.87x |

TFLOP/s is the standard `6 * N * T` estimate (fwd+bwd FLOPs for `N` parameters and `T` tokens); it
includes embedding/optimizer overhead only approximately and is meant for relative comparison.
