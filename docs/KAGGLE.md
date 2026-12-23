# Running the 2× T4 notebooks on Kaggle

**Why:** the development laptop has one 4 GB RTX 3050 and Windows PyTorch has no NCCL, so real multi-GPU runs (`ddp2`, `fsdp2`, `tp2`, `pp2`, …) and the Megatron-Core comparison cannot be produced locally. Kaggle's free **GPU T4 ×2** session (2× Tesla T4 15 GB, Linux, CUDA, NCCL) is enough for both notebooks.

**Status:** both notebooks were run on Kaggle **GPU T4 ×2** on 2026-12-22. Notebook 01 outputs are committed in `benchmarks/results/kaggle_parallel*.{json,md}` (see `docs/BENCHMARKS.md` §7). Notebook 02 ran all four Megatron-Core 0.21.0 cases successfully (`status: ok`, fp32 master weights, finite losses) and its JSONs are committed in `benchmarks/results/megatron_core/{single,ddp2,tp2,pp2}.json` (see `docs/BENCHMARKS.md` §7.2 for the comparison table and caveats).

## 1. Prepare the repository

The setup cell of both notebooks expects the repo either:

**Option A — GitHub clone (recommended).** The public repository is https://github.com/AEX-WEX/forgelm.git and both notebooks now default `REPO_URL` to it, so the setup cell needs no edit. If you fork the repo, edit `REPO_URL` in the setup cell (or add a Kaggle secret named `FORGELM_REPO_URL`, Add-ons → Secrets; the cell checks that environment variable first).

**Option B — zip upload (no GitHub).** Zip the project (without `.venv`, `data`, `runs`) and upload it as a Kaggle Dataset; in the notebook add that dataset, then unzip it into `/kaggle/working/forgelm` before running the setup cell:

```bash
!mkdir -p /kaggle/working/forgelm && unzip -q /kaggle/input/<dataset>/forgelm.zip -d /kaggle/working/forgelm
```

The setup cell then skips `git clone` because `/kaggle/working/forgelm` already exists, and installs the package in editable mode without touching Kaggle's pre-installed PyTorch (`pip install -q --no-deps -e .` plus `pydantic`, `PyYAML`, `rich`).

## 2. Notebook settings

- **Accelerator:** GPU T4 ×2
- **Internet:** On (needed for git/pip; the dataset is tiny)
- **Persistence:** Files only (optional)
- **Session time:** the default 12 h is far more than needed (expect ~10–20 min total for both notebooks).

Notebook 02 additionally installs `megatron-core==0.21.0` from PyPI (Linux wheels; it pulls Triton for fused kernels). The script deliberately uses `get_gpt_layer_local_spec()` — plain PyTorch layers with no Transformer Engine or fused softmax — so the distributed structure is close to ForgeLM's pure-PyTorch layers. The remaining kernel difference (Megatron's local spec uses eager bmm+softmax attention, ForgeLM uses `F.scaled_dot_product_attention`) is documented in `docs/BENCHMARKS.md` §7.2.

## 3. Notebook 01 — `notebooks/kaggle/01_2xt4_parallel_benchmark.ipynb`

| Cell | What it does |
|---|---|
| 1 | Clone/enter repo, editable install (no torch reinstall) |
| 2 | Check torch/CUDA/NCCL and print both T4s; asserts NCCL is available |
| 3 | `forgelm-prepare --dataset tinyshakespeare --out-dir data/shakespeare --vocab-size 1024` (fast, offline after download) |
| 4 | `python benchmarks/kaggle_parallel_bench.py --config configs/kaggle/bench_base.yaml --cases default --steps 40` |
| 5 | Display `benchmarks/results/kaggle_parallel.md` |
| 6 | Optional extended run: `pp2_gpipe,tp2pp2,tp2pp2dp2` with `--steps 12`, results in `benchmarks/results/kaggle_parallel_extended.*` |
| 7 | Print the tail of any case log that contains a traceback/error |

**What the script does per case:** launches `torch.distributed.run --standalone --nproc_per_node=<ranks> -m forgelm.train --config configs/kaggle/bench_base.yaml --device cuda` with `--set` overrides for `parallel.*` (e.g. `parallel.tensor_parallel_size=2`, `parallel.pipeline_parallel_size=2`, `parallel.data_parallel_backend=fsdp2`, `model.tie_embeddings=false` for PP), sets `CUDA_VISIBLE_DEVICES=''` never (GPU run), redirects logs to `runs/kaggle_bench/logs/<case>.log`, parses `metrics.jsonl`, drops the first 20% of steps from timing, and renders per-case: step ms (median), tokens/s, TFLOP/s estimate, peak GPU memory, train loss first → last, status.

Cases (default = first five; on 2 GPUs, `nproc <= 2` are real throughput runs, `nproc > 2` are marked **functional only** because they oversubscribe the GPUs):

| case | nproc | tp | pp | dp | backend | ranks/GPU |
|---|---:|---:|---:|---:|---|---|
| `single` | 1 | 1 | 1 | 1 | ddp | ≤1 |
| `ddp2` | 2 | 1 | 1 | 2 | ddp | 1 |
| `fsdp2` | 2 | 1 | 1 | 2 | fsdp2 | 1 |
| `tp2` | 2 | 2 | 1 | 1 | ddp | 1 |
| `pp2` | 2 | 1 | 2 | 1 | ddp | 1 (1F1B) |
| `pp2_gpipe` | 2 | 1 | 2 | 1 | ddp | 1 (GPipe) |
| `tp2pp2` | 4 | 2 | 2 | 1 | ddp | 2 (functional only on 2 GPUs) |
| `tp2pp2dp2` | 8 | 2 | 2 | 2 | ddp | 4 (functional only on 2 GPUs) |

Model: `configs/kaggle/bench_base.yaml` — 12.9M params, 4 layers, d_model 512, 8 query / 4 KV heads, SwiGLU 1408, untied embeddings, vocab 1024, seq 256, micro-batch 4, global batch 16, **fp16** (T4 has no bf16; the trainer picks up a `GradScaler`, and pipeline runs use static loss scaling ×256), AdamW lr 6e-4 cosine, 40 steps (8 dropped as warm-up).

**Expected runtime:** ~8–12 min for the default cases (dominated by process start-up ×5 + 40 steps each); a few minutes more for the extended cell.

**Artifacts to download** (Kaggle output pane, `/kaggle/working/forgelm/...`):
- `benchmarks/results/kaggle_parallel.json` and `.md`
- optional `benchmarks/results/kaggle_parallel_extended.json` and `.md`
- `runs/kaggle_bench/logs/*.log` if any case failed

Commit the JSON/MD files into `benchmarks/results/` in the repo.

## 4. Notebook 02 — `notebooks/kaggle/02_megatron_core_comparison.ipynb`

Run it in the same session after notebook 01 (it re-runs setup, which also installs Megatron-Core), or on its own.

| Cell | What it does |
|---|---|
| 1 | Setup + `pip install megatron-core==0.21.0` |
| 2 | GPU/NCCL check |
| 3 | Runs four Megatron-Core cases sequentially with `torch.distributed.run`: `single` (`--tp 1 --pp 1`, 1 proc), `ddp2` (`--tp 1 --pp 1`, 2 procs), `tp2` (`--tp 2`, 2 procs), `pp2` (`--pp 2`, 2 procs). Each writes `runs/megatron_bench/<case>.json`; a failure prints the last 40 lines of stderr instead of raising; each case has a 10-minute cap. The setup cell also does `git pull --ff-only` when `/kaggle/working/forgelm` already exists, so re-running the notebook picks up fixes |
| 4 | Renders the side-by-side table against `benchmarks/results/kaggle_parallel.json` (ForgeLM step ms, tokens/s, peak GB vs Megatron-Core) |

`benchmarks/bench_megatron_core.py` details:
- API usage verified against the extracted `megatron-core==0.21.0` source and executed on Kaggle 2× T4 (it is **not** executed on the Windows laptop): `initialize_model_parallel(tensor_model_parallel_size=, pipeline_model_parallel_size=)`, `get_gpt_layer_local_spec()`, `GPTModel(config, transformer_layer_spec, vocab_size=1024, max_sequence_length=256, pre_process=is_pipeline_first_stage(), post_process=is_pipeline_last_stage(), position_embedding_type='rope', rotary_percent=1.0, rotary_base=10000.0, share_embeddings_and_output_weights=False, parallel_output=True)`, `model_parallel_cuda_manual_seed(seed)`, `get_forward_backward_func()`.
- Same GPT shape as ForgeLM's `bench_base.yaml` (4 layers, hidden 512, 8/4 heads, SwiGLU 1408, untied embeddings, vocab 1024, seq 256, micro-batch 4, global batch 16, 40 steps, 8 warm-up dropped, fp16, AdamW lr 6e-4, grad clip 1.0, static loss scaling ×256).
- fp16 runs keep fp32 master weights for AdamW and copy them back to the fp16 parameters after each step (the role of Megatron's own fp16 optimizer); `parallel_output=True` keeps logits vocab-sharded under TP so Megatron's vocab-parallel cross entropy sees the layout it expects.
- Same ForgeLM-style analytic parameter count is printed for both.
- `get_gpt_layer_local_spec()` is the plain-PyTorch local spec (no Transformer Engine, no fused softmax, eager attention `DotProductAttention`), so per-step speed on this 12.9M model is not a like-for-like kernel comparison with ForgeLM's `F.scaled_dot_product_attention`; the scaling curve and memory are the comparable part.
- For `pp2`, the loss is computed on the last pipeline stage and broadcast to the other stages (source rank `(pp-1)*tp` when `pp > 1`, else 0) so rank 0 logs a real loss.
- Megatron-Core with DDP: `bench_megatron_core.py` wraps with `DistributedDataParallel` when `tp == 1 and pp == 1 and world_size > 1`. (If the installed Megatron-Core version requires `--use-torch-fsdp2`/distributed optimizer flags or DDP setup differs, the printed traceback tells you exactly where — pin is 0.21.0.)

**Artifacts:** `runs/megatron_bench/{single,ddp2,tp2,pp2}.json` (reproduced runs); the measured copies are committed at `benchmarks/results/megatron_core/{single,ddp2,tp2,pp2}.json`. The notebook's comparison cell prefers the committed files in `benchmarks/results/megatron_core/` and falls back to `runs/megatron_bench/`, so re-running shows the latest local results if present.

**Measured outcome (2026-12-22):** all four cases `ok`, `master_weights: true`, `loss_finite: true`. Step ms medians: `single` 92.56, `ddp2` 58.02, `tp2` 106.69, `pp2` 67.98; MC scaling 1.00× / 1.60× / 0.87× / 1.36×; peak GB 0.391 / 0.416 / 0.232 / 0.288. The comparison table and caveats (eager local-spec attention vs ForgeLM SDPA; different training data; different TFLOP/s estimators) are in `docs/BENCHMARKS.md` §7.2.

## 5. After the run — checklist

Notebook 01 (done, 2026-12-22):

1. Done — `benchmarks/results/kaggle_parallel.{json,md}` and `kaggle_parallel_extended.{json,md}` are committed; `README.md` and `docs/BENCHMARKS.md` §7 contain the measured numbers.
2. Done — Kaggle environment recorded in `docs/BENCHMARKS.md` §0 / §7: 2× Tesla T4 14.56 GB sm_75, PyTorch 2.11.0+cu130, CUDA 13.0, Python 3.13.16.

Notebook 02 (done, 2026-12-22):

3. Done — `benchmarks/results/megatron_core/{single,ddp2,tp2,pp2}.json` are committed; all four cases `status: ok`, `master_weights: true`, `loss_finite: true`.
4. Done — `docs/BENCHMARKS.md` §7.2 and §8, `README.md`, `docs/RESUME.md`, `docs/INTERVIEW_GUIDE.md` and notebook 02 contain the measured comparison and caveats.
5. Done — committed and pushed with the ForgeLM Kaggle comparison results.
6. Still pending (not doable on 2 GPUs) — 2D/3D NCCL throughput (`tp2pp2`/`tp2pp2dp2` exited 1); 3D functional proof remains the 8-process CPU/`gloo` smoke. Dockerfile build remains unverified locally.

## 6. Troubleshooting

| Symptom | Likely cause / fix |
|---|---|
| `Set REPO_URL to your ForgeLM GitHub repository` | Edit `REPO_URL` in cell 1 or use the zip-upload option (§1) |
| `AssertionError: Enable GPU T4 x2 and Internet` | Notebook settings → Accelerator GPU T4 ×2, Internet On |
| `pip install -e .` fails on torch | The setup cell uses `--no-deps`; only pydantic/PyYAML/rich are installed explicitly. Do not `pip install -r` a requirements file that upgrades torch. |
| `pp2` fails with `tie_embeddings` error | The script sets `model.tie_embeddings=false` automatically for PP cases; if you run `forgelm-train` manually with `pipeline_parallel_size > 1`, add `--set model.tie_embeddings=false`. |
| `tp2` fails on head divisibility | `bench_base.yaml` has 8 Q heads / 4 KV heads, both divisible by 2. For tp=4 use a config with `n_kv_heads % 4 == 0`. |
| Bench case timeout | `--timeout` default is 1200 s per case; check `runs/kaggle_bench/logs/<case>.log`. |
| Megatron-Core import error (`triton`, `apex`, …) | Pin is `megatron-core==0.21.0`; import errors usually mean a version mismatch from a pre-installed package. Restart the kernel after install and re-run. The printed traceback is the ground truth for API drift. |
| Megatron-Core `train_loss_first`/`train_loss_last` are `nan` | Fixed 2026-12-22: the first version ran `torch.optim.AdamW` directly on fp16 parameters (`eps=1e-8` and `(1-beta2)*g^2` underflow in fp16), so weights became NaN after step 0. The script now keeps fp32 master weights and reports `loss_finite`. Pull the latest `main` and re-run the four cases. |
| Megatron-Core `pp2` hangs | Fixed 2026-12-22: `GPTModel` defaulted to `pre_process=True, post_process=True` on every stage, so both stages embedded tokens/computed logits and the p2p activation shapes mismatched. The script now passes `pre_process=is_pipeline_first_stage()` and `post_process=is_pipeline_last_stage()` (as `pretrain_gpt.py` does). Pull the latest `main` and re-run. |
| `tp2pp2` / `tp2pp2dp2` fail with exit 1 on a 2-GPU session | Observed on 2026-12-22: 4 and 8 ranks oversubscribe 2 T4s (2 and 4 ranks/GPU) and the jobs exit 1 before training — NCCL cannot place multiple ranks on one device in a single communicator. Recorded as `failed (exit 1)` in `kaggle_parallel_extended.*`. For 2D/3D functional proof use the 8-process CPU/`gloo` smoke (`docs/BENCHMARKS.md` §6); for real 2D/3D throughput use a node with ≥4 / ≥8 GPUs. |
| Session disconnects | Kaggle sessions are ephemeral: save/download `benchmarks/results/*.json` and `runs/megatron_bench/*.json` as soon as they exist. |
