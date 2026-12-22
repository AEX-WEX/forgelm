"""NVIDIA Megatron-Core reference benchmark with the same GPT shape as ForgeLM.

Run under ``torchrun`` on Linux + CUDA (e.g. Kaggle 2x T4)::

    torchrun --standalone --nproc_per_node=1 benchmarks/bench_megatron_core.py --out runs/megatron_bench/single.json
    torchrun --standalone --nproc_per_node=2 benchmarks/bench_megatron_core.py --out runs/megatron_bench/ddp2.json
    torchrun --standalone --nproc_per_node=2 benchmarks/bench_megatron_core.py --tp 2 --out runs/megatron_bench/tp2.json
    torchrun --standalone --nproc_per_node=2 benchmarks/bench_megatron_core.py --pp 2 --out runs/megatron_bench/pp2.json

The model matches ``configs/kaggle/bench_base.yaml``: 4 layers, hidden 512, 8 heads
(4 KV heads, GQA), SwiGLU FFN 1408, RMSNorm, RoPE (split-half), no bias, untied
embeddings, vocab 1024, seq 256, micro-batch 4, global batch 16.

Megatron-Core is *not* exercised on the Windows dev laptop: recent releases import
Triton unconditionally and NCCL is unavailable there. The script is written against
Megatron-Core 0.21.x's public APIs (``initialize_model_parallel``, ``GPTModel``,
``get_gpt_layer_local_spec`` - pure PyTorch layers, no Transformer Engine) and is
executed by ``notebooks/kaggle/02_megatron_core_comparison.ipynb``.

Notes on fairness:
* Megatron-Core's ``GPTModel`` returns per-token loss ``[B, S]``; we take the mean
  in ``loss_func`` exactly like ``pretrain_gpt.py`` does.
* fp16 uses static loss scaling (multiply the loss by 256 before backward, divide
  gradients by 256 before clipping), mirroring ``forgelm``'s pipeline fp16 path.
* The optimizer is plain ``torch.optim.AdamW`` for both stacks (Megatron's fused
  ``DistributedOptimizer`` is not used). For fp16/bf16 it updates fp32 **master weights**
  that are copied back to the low-precision model parameters after every step -- the role
  of Megatron's ``Float16OptimizerWithFloat16Params``. Running AdamW directly on fp16
  parameters is numerically broken: ``eps=1e-8`` and ``(1-beta2)*g^2`` underflow in fp16,
  so the first step produces NaNs.
* ``GPTModel`` gets ``pre_process``/``post_process`` from ``parallel_state`` (as
  ``pretrain_gpt.py`` does). Without that, every pipeline stage embeds tokens and computes
  logits, the p2p activation shapes do not match, and ``pp2`` hangs.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP


def analytic_params(num_layers: int, hidden: int, heads: int, kv_heads: int, ff: int, vocab: int) -> int:
    head_dim = hidden // heads
    embed = vocab * hidden
    out = vocab * hidden  # untied embeddings (required for pipeline parallelism)
    qkv = hidden * (heads * head_dim) + 2 * hidden * (kv_heads * head_dim)
    attn_out = heads * head_dim * hidden
    mlp = 3 * hidden * ff
    norms = 2 * hidden
    return embed + out + num_layers * (qkv + attn_out + mlp + norms) + hidden


class StepIterator:
    """Yields ``num_microbatches`` deterministic batches for one optimizer step."""

    def __init__(
        self,
        *,
        step: int,
        num_microbatches: int,
        micro_batch_size: int,
        seq_len: int,
        vocab_size: int,
        device: torch.device,
        data_parallel_rank: int,
        data_parallel_size: int,
        seed: int,
    ) -> None:
        self.step = step
        self.num_microbatches = num_microbatches
        self.micro_batch_size = micro_batch_size
        self.seq_len = seq_len
        self.vocab_size = vocab_size
        self.device = device
        self.dp_rank = data_parallel_rank
        self.dp_size = data_parallel_size
        self.seed = seed
        self.index = 0
        self.mask = (
            torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device), diagonal=1)
            .unsqueeze(0)
            .unsqueeze(0)
        )

    def __iter__(self) -> StepIterator:
        return self

    def __next__(self) -> dict[str, torch.Tensor]:
        if self.index >= self.num_microbatches:
            raise StopIteration
        micro = self.index
        self.index += 1
        gen = torch.Generator(device=self.device)
        gen.manual_seed(self.seed + self.step * 100_003 + (micro * self.dp_size + self.dp_rank) * 977)
        full = torch.randint(
            0, self.vocab_size, (self.micro_batch_size, self.seq_len + 1), generator=gen, device=self.device
        )
        tokens = full[:, :-1].contiguous()
        labels = full[:, 1:].contiguous()
        position_ids = (
            torch.arange(self.seq_len, device=self.device).unsqueeze(0).expand(self.micro_batch_size, -1)
        )
        return {"tokens": tokens, "labels": labels, "position_ids": position_ids, "attention_mask": self.mask}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--pp", type=int, default=1)
    p.add_argument("--num-layers", type=int, default=4)
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--kv-heads", type=int, default=4)
    p.add_argument("--ff", type=int, default=1408)
    p.add_argument("--vocab", type=int, default=1024)
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--micro-batch-size", type=int, default=4)
    p.add_argument("--global-batch-size", type=int, default=16)
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--warmup-steps", type=int, default=8)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--precision", default="fp16", choices=["fp16", "bf16", "fp32"])
    p.add_argument("--loss-scale", type=float, default=256.0)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dist.init_process_group(backend="nccl")
    out_path = Path(args.out)
    result: dict[str, Any] = {
        "framework": "megatron-core",
        "status": "error",
        "tp": args.tp,
        "pp": args.pp,
        "world": world,
        "dp": world // (args.tp * args.pp),
        "args": vars(args),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "python": sys.version.split()[0],
        "gpu": torch.cuda.get_device_name(local_rank),
    }
    try:
        from megatron.core import parallel_state
        from megatron.core.models.gpt import GPTModel
        from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
        from megatron.core.pipeline_parallel import get_forward_backward_func
        from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
        from megatron.core.transformer.transformer_config import TransformerConfig

        try:
            from importlib.metadata import version as pkg_version

            result["megatron_core_version"] = pkg_version("megatron-core")
        except Exception:
            result["megatron_core_version"] = "unknown"

        dp_size = world // (args.tp * args.pp)
        if dp_size > 1 and (args.tp > 1 or args.pp > 1):
            raise NotImplementedError(
                "this reference script supports DP>1 only with TP=PP=1 (plain torch DDP on the world group)"
            )
        use_fp16 = args.precision == "fp16"
        use_bf16 = args.precision == "bf16"
        if use_fp16 and not torch.cuda.get_device_capability(device)[0] >= 7:
            raise RuntimeError("fp16 tensor cores need Volta+")
        param_dtype = torch.float16 if use_fp16 else (torch.bfloat16 if use_bf16 else torch.float32)
        loss_scale = float(args.loss_scale) if use_fp16 else 1.0

        parallel_state.initialize_model_parallel(
            tensor_model_parallel_size=args.tp, pipeline_model_parallel_size=args.pp
        )
        model_parallel_cuda_manual_seed(args.seed)
        torch.manual_seed(args.seed)

        config = TransformerConfig(
            num_layers=args.num_layers,
            hidden_size=args.hidden,
            num_attention_heads=args.heads,
            num_query_groups=args.kv_heads,
            ffn_hidden_size=args.ff,
            kv_channels=args.hidden // args.heads,
            use_cpu_initialization=True,
            params_dtype=param_dtype,
            pipeline_dtype=param_dtype,
            fp16=use_fp16,
            bf16=use_bf16,
            add_bias_linear=False,
            normalization="RMSNorm",
            layernorm_epsilon=1e-5,
            gated_linear_unit=True,
            activation_func=F.silu,
            rotary_interleaved=False,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            bias_activation_fusion=False,
            masked_softmax_fusion=False,
            bias_dropout_fusion=False,
            apply_rope_fusion=False,
            gradient_accumulation_fusion=False,
            transformer_impl="local",
            tensor_model_parallel_size=args.tp,
            pipeline_model_parallel_size=args.pp,
        )
        layer_spec = get_gpt_layer_local_spec()
        is_first_stage = parallel_state.is_pipeline_first_stage()
        is_last_stage = parallel_state.is_pipeline_last_stage()
        model = GPTModel(
            config=config,
            transformer_layer_spec=layer_spec,
            vocab_size=args.vocab,
            max_sequence_length=args.seq_len,
            pre_process=is_first_stage,
            post_process=is_last_stage,
            position_embedding_type="rope",
            rotary_base=10000,
            rotary_percent=1.0,
            share_embeddings_and_output_weights=False,
            # Keep logits vocab-sharded under TP: Megatron's vocab-parallel cross entropy
            # expects the sharded layout (gathering them first double-counts the softmax
            # denominator). This matches pretrain_gpt.py.
            parallel_output=True,
        ).to(device)

        dp_rank = 0
        if dp_size > 1:
            dp_rank = parallel_state.get_data_parallel_rank()
            model = DDP(model, device_ids=[local_rank], output_device=local_rank)

        model_params = list(model.parameters())
        use_master_weights = param_dtype != torch.float32
        if use_master_weights:
            # fp16/bf16 AdamW on raw low-precision parameters underflows to NaN; keep fp32
            # master copies (the role of Megatron's Float16OptimizerWithFloat16Params) and
            # copy them back to the low-precision model parameters after each step.
            optimizer_params = [
                torch.nn.Parameter(p.detach().float().clone(), requires_grad=True) for p in model_params
            ]
            master_params: list[torch.nn.Parameter] | None = optimizer_params
        else:
            optimizer_params = model_params
            master_params = None
        optimizer = torch.optim.AdamW(
            optimizer_params, lr=args.lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1
        )
        forward_backward_func = get_forward_backward_func()
        num_microbatches = args.global_batch_size // (args.micro_batch_size * dp_size)
        # Global rank of the loss owner: last pipeline stage, tensor-parallel rank 0.
        # (Rank order in initialize_model_parallel is tp fastest, pp slowest; when pp == 1
        # every DP replica owns its own loss, so rank 0 is a valid source for the broadcast.)
        loss_src = (args.pp - 1) * args.tp if args.pp > 1 else 0
        params = analytic_params(args.num_layers, args.hidden, args.heads, args.kv_heads, args.ff, args.vocab)

        def forward_step_func(data_iterator: Any, model_chunk: Any) -> tuple[Any, Any]:
            batch = next(data_iterator)
            labels = batch["labels"] if is_last_stage else None
            output = model_chunk(
                batch["tokens"], batch["position_ids"], batch["attention_mask"], labels=labels
            )
            if not is_last_stage:
                return output, lambda x: (x, {"loss": None})

            def loss_func(output_tensor: torch.Tensor) -> tuple[torch.Tensor, dict[str, Any]]:
                loss = output_tensor.float().mean()
                return loss * loss_scale, {"loss": loss.detach()}

            return output, loss_func

        def run_step(step: int) -> float:
            optimizer.zero_grad(set_to_none=True)
            for p in model_params:
                p.grad = None
            data_iterator = StepIterator(
                step=step,
                num_microbatches=num_microbatches,
                micro_batch_size=args.micro_batch_size,
                seq_len=args.seq_len,
                vocab_size=args.vocab,
                device=device,
                data_parallel_rank=dp_rank,
                data_parallel_size=dp_size,
                seed=args.seed,
            )
            losses = forward_backward_func(
                forward_step_func=forward_step_func,
                data_iterator=data_iterator,
                model=[model],
                num_microbatches=num_microbatches,
                seq_length=args.seq_len,
                micro_batch_size=args.micro_batch_size,
                forward_only=False,
            )
            if loss_scale != 1.0:
                for p in model_params:
                    if p.grad is not None:
                        p.grad.div_(loss_scale)
            if master_params is not None:
                for master, p in zip(master_params, model_params, strict=True):
                    master.grad = p.grad.detach().float().clone() if p.grad is not None else None
                torch.nn.utils.clip_grad_norm_(master_params, 1.0)
                optimizer.step()
                with torch.no_grad():
                    for master, p in zip(master_params, model_params, strict=True):
                        p.copy_(master)
                optimizer.zero_grad(set_to_none=True)
                for p in model_params:
                    p.grad = None
            else:
                torch.nn.utils.clip_grad_norm_(model_params, 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                for p in model_params:
                    p.grad = None
            # Every stage must call the collective, so compute the loss on the last stage and
            # broadcast it to the other stages (needed for logging on rank 0 when pp > 1).
            loss_tensor = torch.zeros(1, device=device)
            if is_last_stage and losses:
                values = [float(item["loss"]) for item in losses if item and item.get("loss") is not None]
                if values:
                    loss_tensor[0] = sum(values) / len(values)
            dist.broadcast(loss_tensor, src=loss_src)
            return float(loss_tensor.item())

        # Warm-up + measurement.
        losses: list[float] = []
        times_ms: list[float] = []
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        for step in range(args.steps):
            if step == args.warmup_steps:
                torch.cuda.synchronize(device)
                dist.barrier()
                times_ms = []
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            loss = run_step(step)
            torch.cuda.synchronize(device)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            if step >= args.warmup_steps:
                times_ms.append(elapsed_ms)
            losses.append(loss)
            if step == args.warmup_steps:
                # reset loss tracking after warm-up
                losses = [loss]
        dist.barrier()

        measured = times_ms or [float("nan")]
        median_ms = statistics.median(measured)
        tokens_per_step = args.global_batch_size * args.seq_len
        sorted_ms = sorted(measured)
        p90 = sorted_ms[min(len(sorted_ms) - 1, int(0.9 * (len(sorted_ms) - 1)))]
        if rank == 0:
            result.update(
                {
                    "status": "ok",
                    "dp": dp_size,
                    "micro_batch_size": args.micro_batch_size,
                    "grad_accum_steps": num_microbatches,
                    "tokens_per_step": tokens_per_step,
                    "steps": args.steps,
                    "warmup_steps": args.warmup_steps,
                    "steps_timed": len(times_ms),
                    "step_ms_median": round(median_ms, 2),
                    "step_ms_min": round(min(measured), 2),
                    "step_ms_p90": round(p90, 2),
                    "tokens_per_sec": round(tokens_per_step / (median_ms / 1000.0), 1),
                    "tflops_est": round(6.0 * params * tokens_per_step / (median_ms / 1000.0) / 1e12, 3),
                    "peak_mem_gb": round(torch.cuda.max_memory_allocated(device) / 2**30, 3),
                    "params": params,
                    "master_weights": use_master_weights,
                    "loss_finite": all(math.isfinite(v) for v in losses),
                    "train_loss_first": round(losses[0], 4) if losses else None,
                    "train_loss_last": round(losses[-1], 4) if losses else None,
                    "precision": args.precision,
                    "seed": args.seed,
                }
            )
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc()
        if rank == 0:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        raise
    finally:
        if rank == 0:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
