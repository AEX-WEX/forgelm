"""The ForgeLM training loop.

One :class:`Trainer` handles every parallelism layout:

* ``pp_size == 1``: gradient accumulation over micro-batches with DDP or FSDP2.
* ``pp_size > 1``: pipeline schedule (GPipe / 1F1B) with optional TP and DP.

The loop is deterministic given ``(config, seed)``: batch indices depend only on
``(seed, step)`` and the LR schedule is a pure function of the step, so resuming
from a checkpoint reproduces the same trajectory.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from forgelm.config import (
    Config,
    cosine_lr,
    microbatch_plan,
    resolve_precision,
)
from forgelm.data.dataset import PackedTokenDataset, eval_batch_indices, sample_batch_indices
from forgelm.models.transformer import build_model
from forgelm.parallel.data_parallel import (
    grad_norm_and_clip,
    set_fsdp_grad_sync,
    wrap_data_parallel,
)
from forgelm.parallel.distributed import DistributedContext, barrier_if_distributed
from forgelm.parallel.mappings import ParallelGroups, global_rank
from forgelm.parallel.pipeline import PipelineSchedule, build_pipeline_schedule
from forgelm.training.checkpoint import (
    META_FILE,
    export_model,
    find_latest_step_dir,
    is_fsdp2_module,
    load_checkpoint,
    prune_checkpoints,
    save_checkpoint,
    unwrap_model,
)
from forgelm.training.metrics import MetricsLogger, flops_per_token, peak_flops_for
from forgelm.utils import get_logger, load_rng_state, rng_state, set_seed

log = get_logger("forgelm.train")


@dataclass
class TrainState:
    step: int = 0
    tokens_seen: int = 0
    best_val_loss: float = float("inf")


def run_fingerprint(config: Config) -> str:
    """Fingerprint of everything that must match when resuming a run."""

    payload = {
        "model": config.model.model_dump(mode="json"),
        "parallel": config.parallel.model_dump(mode="json"),
        "data": config.data.model_dump(mode="json") if config.data else None,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def build_optimizer(model: torch.nn.Module, config: Config, device: torch.device) -> torch.optim.Optimizer:
    """AdamW with weight decay only on matrices/embeddings (ndim >= 2)."""

    decay: list[torch.nn.Parameter] = []
    no_decay: list[torch.nn.Parameter] = []
    seen: set[int] = set()
    for _, param in model.named_parameters():
        if not param.requires_grad or id(param) in seen:
            continue
        seen.add(id(param))
        (decay if param.ndim >= 2 else no_decay).append(param)
    groups = [
        {"params": decay, "weight_decay": config.train.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    use_fused = device.type == "cuda" and not is_fsdp2_module(model)
    return torch.optim.AdamW(
        groups,
        lr=config.train.lr,
        betas=(config.train.beta1, config.train.beta2),
        eps=config.train.adam_eps,
        fused=use_fused,
    )


def broadcast_manual_dp_params(model: torch.nn.Module, groups: ParallelGroups) -> None:
    """Ensure DP replicas start with identical weights when not using torch DDP."""

    if groups.dp_size <= 1 or groups.dp_group is None or not dist.is_initialized():
        return
    src = global_rank(0, groups.pp_rank, groups.tp_rank, groups.tp_size, groups.pp_size)
    with torch.no_grad():
        for param in model.parameters():
            dist.broadcast(param.data, src=src, group=groups.dp_group)


class Trainer:
    """End-to-end trainer: data, model, parallel wrapping, optimisation, eval, checkpoints."""

    def __init__(
        self,
        config: Config,
        *,
        ctx: DistributedContext,
        groups: ParallelGroups,
    ) -> None:
        self.config = config
        self.tcfg = config.train
        self.mcfg = config.model
        self.pcfg = config.parallel
        self.dcfg = config.data
        self.ctx = ctx
        self.groups = groups
        self.device = ctx.device
        self.is_main = groups.global_rank == 0
        self.world_size = groups.world_size
        self.grad_accum = microbatch_plan(
            self.tcfg.global_batch_size, self.tcfg.micro_batch_size, groups.dp_size
        )
        self.precision = resolve_precision(self.tcfg.precision, self.device.type)
        self.output_dir = Path(self.tcfg.output_dir)
        self.ckpt_root = self.output_dir / "checkpoints"
        self.run_fingerprint = run_fingerprint(config)

        if self.dcfg is None:
            raise ValueError("config.data is required for training (run `forgelm-prepare` first)")

        set_seed(self.tcfg.seed, deterministic=self.tcfg.deterministic)
        if self.precision == "bf16" and self.device.type == "cuda" and not torch.cuda.is_bf16_supported():
            raise ValueError("bf16 is not supported on this GPU (e.g. T4). Use precision: fp16 or fp32.")
        if self.pcfg.data_parallel_backend == "fsdp2" and groups.tp_size > 1 and groups.dp_size > 1:
            raise NotImplementedError("FSDP2 is not supported together with tensor parallelism")

        # ------------------------------------------------------------------ model
        raw_model = build_model(self.mcfg, groups).to(self.device)
        if self.tcfg.compile:
            if groups.pp_size > 1:
                raise ValueError("torch.compile is only supported with pipeline_parallel_size == 1")
            raw_model = torch.compile(raw_model)  # type: ignore[assignment]
        self.raw_model = raw_model
        self.model: torch.nn.Module = wrap_data_parallel(
            raw_model,
            groups=groups,
            parallel_config=self.pcfg,
            model_config=self.mcfg,
            device=self.device,
            precision=self.precision,
        )
        self.fsdp_active = is_fsdp2_module(self.model)
        self.ddp_active = isinstance(self.model, DistributedDataParallel)
        self.manual_dp = groups.pp_size > 1 and groups.dp_size > 1 and not self.fsdp_active
        if self.manual_dp:
            broadcast_manual_dp_params(unwrap_model(self.model), groups)

        # ------------------------------------------------------------------ optimisation
        self.optimizer = build_optimizer(self.model, config, self.device)
        self.scaler: torch.amp.GradScaler | None = None
        if self.precision == "fp16" and self.device.type == "cuda":
            self.scaler = torch.amp.GradScaler("cuda", enabled=True)

        # ------------------------------------------------------------------ data
        self.train_ds = PackedTokenDataset(self.dcfg.train_bin, self.tcfg.seq_len, self.dcfg.dtype)
        self.val_ds = PackedTokenDataset(self.dcfg.val_bin, self.tcfg.seq_len, self.dcfg.dtype)
        self.pipeline: PipelineSchedule | None = None
        self.pipeline_backward_scale = 1.0
        if groups.pp_size > 1:
            comm_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(self.precision, torch.float32)
            assert not self.ddp_active
            unwrapped = unwrap_model(self.model)
            assert hasattr(unwrapped, "embed")
            if self.scaler is not None:
                # fp16 pipeline: GradScaler cannot see the per-stage backward calls,
                # so the schedule applies static loss scaling and the trainer
                # unscales gradients before clipping / the optimizer step.
                self.pipeline_backward_scale = 256.0
                self.scaler = None
            self.pipeline = build_pipeline_schedule(
                unwrapped,  # type: ignore[arg-type]
                groups,
                num_microbatches=self.grad_accum,
                activation_shape=(self.tcfg.micro_batch_size, self.tcfg.seq_len, self.mcfg.d_model),
                comm_dtype=comm_dtype,
                device=self.device,
                schedule=self.pcfg.pipeline_schedule,
                backward_scale=self.pipeline_backward_scale,
            )

        # ------------------------------------------------------------------ logging / state
        self.state = TrainState()
        self.started_at = time.time()
        self._tokens_per_step = self.tcfg.global_batch_size * self.tcfg.seq_len
        device_name = ""
        if self.device.type == "cuda":
            device_name = torch.cuda.get_device_name(self.device)
        self._flops_per_token = flops_per_token(self.mcfg, self.tcfg.seq_len)
        self._peak_flops = peak_flops_for(device_name) if device_name else None
        self.metrics = MetricsLogger(
            self.output_dir,
            enabled=self.is_main,
            tensorboard=self.tcfg.tensorboard,
            wandb_project=self.tcfg.wandb_project,
            run_name=self.output_dir.name,
            config=config.model_dump(mode="json"),
        )
        if self.is_main:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            self.config.to_yaml(self.output_dir / "config.yaml")

        resumed = False
        if self.tcfg.resume:
            resumed = self._maybe_resume()

        if self.is_main:
            log.info("ForgeLM training | %s", "resumed" if resumed else "fresh run")
            log.info(
                "  model: %s | full params: %s | local params/rank: %s",
                f"L{self.mcfg.n_layers} d{self.mcfg.d_model} H{self.mcfg.n_heads}/{self.mcfg.n_kv_heads} V{self.mcfg.vocab_size}",
                f"{self.mcfg.num_parameters():,}",
                f"{cast(Any, unwrap_model(self.model)).num_parameters():,}"
                if not self.fsdp_active
                else "sharded",
            )
            log.info(
                "  parallel: world=%d tp=%d pp=%d dp=%d backend=%s | grad_accum=%d | global_batch=%d seq=%d",
                self.world_size,
                groups.tp_size,
                groups.pp_size,
                groups.dp_size,
                self.pcfg.data_parallel_backend,
                self.grad_accum,
                self.tcfg.global_batch_size,
                self.tcfg.seq_len,
            )
            log.info(
                "  optimisation: precision=%s lr=%g max_steps=%d train_tokens=%.2fM | device=%s",
                self.precision,
                self.tcfg.lr,
                self.tcfg.max_steps,
                len(self.train_ds) * self.tcfg.seq_len / 1e6,
                device_name or self.device.type,
            )
        barrier_if_distributed()

    # ------------------------------------------------------------------ context helpers
    def _autocast(self) -> Any:
        if self.device.type == "cuda" and self.precision in ("bf16", "fp16"):
            dtype = torch.bfloat16 if self.precision == "bf16" else torch.float16
            return torch.autocast(device_type="cuda", dtype=dtype)
        return contextlib.nullcontext()

    # ------------------------------------------------------------------ resume
    def _maybe_resume(self) -> bool:
        latest = find_latest_step_dir(self.ckpt_root)
        if latest is None:
            return False
        meta_path = latest / META_FILE
        if not meta_path.is_file():
            return False
        meta = torch.load(meta_path, map_location="cpu", weights_only=False)
        if meta.get("run_fingerprint") != self.run_fingerprint:
            raise RuntimeError(
                f"Checkpoint {latest} was created with a different model/parallel/data config "
                f"(fingerprint {meta.get('run_fingerprint')} != {self.run_fingerprint}). "
                "Use a new output_dir or disable resume."
            )
        if meta.get("world_size") != self.world_size:
            raise RuntimeError(
                f"Checkpoint {latest} expects world_size={meta.get('world_size')} but got {self.world_size}. "
                "Relaunch with the same number of processes."
            )
        meta = load_checkpoint(latest, model=self.model, optimizer=self.optimizer, groups=self.groups)
        self.state.step = int(meta.get("step", 0))
        self.state.tokens_seen = int(meta.get("tokens_seen", self.state.step * self._tokens_per_step))
        self.state.best_val_loss = float(meta.get("best_val_loss", float("inf")))
        if "rng" in meta and self.world_size == 1:
            load_rng_state(meta["rng"])
        log.info("Resumed from %s at step %d", latest.name, self.state.step)
        return True

    # ------------------------------------------------------------------ one optimisation step
    def _load_microbatch_batches(self, step: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
        indices = sample_batch_indices(
            len(self.train_ds),
            global_batch_size=self.tcfg.global_batch_size,
            micro_batch_size=self.tcfg.micro_batch_size,
            grad_accum_steps=self.grad_accum,
            step=step,
            seed=self.tcfg.seed,
            dp_rank=self.groups.dp_rank,
            dp_size=self.groups.dp_size,
        )
        batches = []
        for mb in range(self.grad_accum):
            x, y = self.train_ds.get_batch(indices[mb])
            batches.append((x, y))
        return batches

    def _train_step(self, step: int) -> float:
        batches = self._load_microbatch_batches(step)

        if self.pipeline is not None:
            unwrapped = unwrap_model(self.model)
            is_first = bool(unwrapped.is_first_stage)
            is_last = bool(unwrapped.is_last_stage)
            micro_batches = []
            for x, y in batches:
                x_dev = x.to(self.device, non_blocking=True) if is_first else None
                y_dev = y.to(self.device, non_blocking=True) if is_last else None
                micro_batches.append((x_dev, y_dev))
            with self._autocast():
                loss = self.pipeline.run_step(micro_batches)
            if self.pipeline_backward_scale != 1.0:
                inv_scale = 1.0 / self.pipeline_backward_scale
                for param in self.model.parameters():
                    if param.grad is not None:
                        param.grad.mul_(inv_scale)
            if self.manual_dp:
                assert self.groups.dp_group is not None
                for param in self.model.parameters():
                    if param.grad is not None:
                        dist.all_reduce(param.grad, op=dist.ReduceOp.SUM, group=self.groups.dp_group)
            return loss

        # Non-pipeline path: gradient accumulation over micro-batches.
        loss_sum = 0.0
        for mb, (x, y) in enumerate(batches):
            x_dev = x.to(self.device, non_blocking=True)
            y_dev = y.to(self.device, non_blocking=True)
            is_last_mb = mb == self.grad_accum - 1
            if self.fsdp_active:
                set_fsdp_grad_sync(self.model, sync=is_last_mb, is_last_backward=is_last_mb)
            sync_ctx = (
                self.model.no_sync()  # type: ignore[operator]
                if self.ddp_active and not is_last_mb
                else contextlib.nullcontext()
            )
            with sync_ctx:
                with self._autocast():
                    output = self.model(x_dev, y_dev, return_logits=False)
                loss = output.loss
                assert loss is not None
                scaled_loss = loss * (1.0 / self.grad_accum)
                if self.scaler is not None:
                    self.scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()
            loss_sum += float(loss.detach().item())
        return loss_sum / self.grad_accum

    def _clip_and_step(self) -> float:
        if self.scaler is not None:
            self.scaler.unscale_(self.optimizer)
        if self.fsdp_active:
            reduce_group = self.groups.dp_group
        elif self.groups.tp_size > 1:
            reduce_group = self.groups.tp_group
        else:
            reduce_group = None
        grad_norm = grad_norm_and_clip(self.model, self.tcfg.grad_clip, reduce_group=reduce_group)
        if self.scaler is not None:
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            self.optimizer.step()
        return grad_norm

    # ------------------------------------------------------------------ evaluation
    def evaluate(self) -> float:
        was_training = self.model.training
        self.model.eval()
        losses: list[float] = []
        with torch.no_grad():
            for i in range(self.tcfg.eval_iters):
                indices = eval_batch_indices(
                    len(self.val_ds),
                    batch_size=self.tcfg.micro_batch_size,
                    batch_idx=i,
                    dp_rank=self.groups.dp_rank,
                    dp_size=self.groups.dp_size,
                )
                x, y = self.val_ds.get_batch(indices)
                if self.pipeline is not None:
                    unwrapped = unwrap_model(self.model)
                    x_dev = x.to(self.device) if bool(unwrapped.is_first_stage) else None
                    y_dev = y.to(self.device) if bool(unwrapped.is_last_stage) else None
                    with self._autocast():
                        loss_val = self.pipeline.run_forward_only([(x_dev, y_dev)])
                    if loss_val is not None:
                        losses.append(loss_val)
                else:
                    x_dev = x.to(self.device)
                    y_dev = y.to(self.device)
                    with self._autocast():
                        output = self.model(x_dev, y_dev, return_logits=False)
                    assert output.loss is not None
                    losses.append(float(output.loss.detach().item()))

        local_mean = sum(losses) / len(losses) if losses else 0.0
        if self.groups.dp_size > 1 and self.groups.dp_group is not None and dist.is_initialized():
            t = torch.tensor([local_mean], dtype=torch.float64, device=self.device)
            dist.all_reduce(t, op=dist.ReduceOp.SUM, group=self.groups.dp_group)
            local_mean = float(t.item()) / self.groups.dp_size
        if was_training:
            self.model.train()
        return local_mean

    # ------------------------------------------------------------------ checkpoints
    def save(self, step: int) -> Path:
        ckpt_dir = self.ckpt_root / f"step_{step:06d}"
        meta: dict[str, Any] = {
            "step": step,
            "tokens_seen": self.state.tokens_seen,
            "best_val_loss": self.state.best_val_loss,
            "run_fingerprint": self.run_fingerprint,
            "world_size": self.world_size,
            "tp_size": self.groups.tp_size,
            "pp_size": self.groups.pp_size,
            "dp_size": self.groups.dp_size,
            "model_config": self.mcfg.model_dump(mode="json"),
        }
        if self.world_size == 1:
            meta["rng"] = rng_state()
        save_checkpoint(
            ckpt_dir,
            model=self.model,
            optimizer=self.optimizer,
            groups=self.groups,
            step=step,
            meta=meta,
        )
        if self.is_main:
            (self.ckpt_root / "latest.txt").write_text(ckpt_dir.name, encoding="utf-8")
            prune_checkpoints(self.ckpt_root, self.tcfg.keep_last_k)
            log.info("Saved checkpoint %s", ckpt_dir)
        barrier_if_distributed()
        return ckpt_dir

    def export(self, out_dir: str | Path, *, step: int) -> Path:
        out = export_model(
            self.model,
            self.groups,
            out_dir,
            config=self.config.model_dump(mode="json"),
            tokenizer_path=self.dcfg.tokenizer_path if self.dcfg else None,
            step=step,
        )
        return out

    # ------------------------------------------------------------------ sampling at the end
    def _write_samples(self, model_dir: Path) -> None:
        """Generate a few completions from the exported model (rank 0 only)."""

        try:
            from forgelm.inference.generate import generate, load_inference_model

            device = "cuda" if self.device.type == "cuda" else "cpu"
            model, model_cfg, tokenizer = load_inference_model(model_dir, device=device)
            if tokenizer is None:
                return
            prompts = ["Once upon a time", "The little girl"]
            # Add a real validation prompt (first 48 tokens of the validation shard).
            if len(self.val_ds.tokens) > 64:
                val_prompt = tokenizer.decode(self.val_ds.tokens[:48].tolist()).strip().replace("\n", " ")
                if val_prompt:
                    prompts.append(val_prompt[:200])
            generator = torch.Generator(device=device)
            generator.manual_seed(self.tcfg.seed)
            lines: list[str] = []
            for prompt in prompts:
                ids = tokenizer.encode(prompt, allow_special=True)
                if not ids:
                    continue
                budget = min(128, model_cfg.max_seq_len - len(ids))
                if budget <= 0:
                    continue
                out = generate(
                    model,
                    torch.tensor([ids], dtype=torch.long, device=device),
                    max_new_tokens=budget,
                    temperature=0.8,
                    top_k=50,
                    top_p=0.95,
                    eos_token_id=tokenizer.eos_token_id,
                    generator=generator,
                )
                lines.append(f"PROMPT: {prompt}\n{tokenizer.decode(out[0].tolist())}\n")
            (self.output_dir / "samples.txt").write_text("\n".join(lines), encoding="utf-8")
            log.info("Wrote samples to %s", self.output_dir / "samples.txt")
        except Exception as exc:  # pragma: no cover - sampling must never fail training
            log.warning("Sample generation skipped: %s", exc)

    # ------------------------------------------------------------------ main loop
    def train(self) -> dict[str, Any]:
        tcfg = self.tcfg
        step = self.state.step
        log_every = tcfg.log_interval
        interrupted = False
        try:
            while step < tcfg.max_steps:
                lr = cosine_lr(
                    step,
                    lr=tcfg.lr,
                    min_lr=tcfg.min_lr,
                    warmup_steps=tcfg.warmup_steps,
                    max_steps=tcfg.max_steps,
                )
                for group in self.optimizer.param_groups:
                    group["lr"] = lr

                self.model.train()
                self.optimizer.zero_grad(set_to_none=True)
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                train_loss = self._train_step(step)
                grad_norm = self._clip_and_step()
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                elapsed = time.perf_counter() - t0

                self.state.step = step + 1
                self.state.tokens_seen += self._tokens_per_step
                tokens_per_sec = self._tokens_per_step / max(elapsed, 1e-9)
                tflops = self._tokens_per_step * self._flops_per_token / max(elapsed, 1e-9) / 1e12
                mfu = tflops / (self._peak_flops / 1e12) if self._peak_flops else None
                mem_gb = (
                    torch.cuda.max_memory_allocated(self.device) / 2**30
                    if self.device.type == "cuda"
                    else None
                )

                if (step + 1) % log_every == 0 or step == 0 or step + 1 == tcfg.max_steps:
                    metrics: dict[str, Any] = {
                        "train/loss": train_loss,
                        "train/lr": lr,
                        "train/grad_norm": grad_norm,
                        "perf/step_time_ms": elapsed * 1000.0,
                        "perf/tokens_per_sec": tokens_per_sec,
                        "perf/tflops": tflops,
                        "tokens_seen": self.state.tokens_seen,
                    }
                    if mfu is not None:
                        metrics["perf/mfu"] = mfu
                    if mem_gb is not None:
                        metrics["perf/peak_mem_gb"] = mem_gb
                    self.metrics.log(metrics, step + 1)
                    if self.is_main:
                        loss_str = f"{train_loss:.4f}" if train_loss is not None else "n/a"
                        extra = f" | {mfu * 100:.1f}% MFU" if mfu is not None else ""
                        log.info(
                            "step %d/%d | loss %s | lr %.2e | gnorm %.2f | %.1f ms | %.1fk tok/s | %.3f TFLOP/s%s%s",
                            step + 1,
                            tcfg.max_steps,
                            loss_str,
                            lr,
                            grad_norm,
                            elapsed * 1000.0,
                            tokens_per_sec / 1000.0,
                            tflops,
                            extra,
                            f" | {mem_gb:.2f} GB" if mem_gb is not None else "",
                        )

                # Evaluation + best checkpoint.
                if (step + 1) % tcfg.eval_interval == 0 or step + 1 == tcfg.max_steps:
                    val_loss = self.evaluate()
                    val_ppl = math.exp(min(val_loss, 20.0))
                    self.metrics.log({"eval/loss": val_loss, "eval/perplexity": val_ppl}, step + 1)
                    if self.is_main:
                        log.info(
                            "eval @ step %d | val loss %.4f | perplexity %.2f", step + 1, val_loss, val_ppl
                        )
                    if val_loss < self.state.best_val_loss:
                        self.state.best_val_loss = val_loss
                        self.export(self.ckpt_root / "best", step=step + 1)
                        if self.is_main:
                            log.info("New best model (val loss %.4f) exported to checkpoints/best", val_loss)
                    barrier_if_distributed()

                # Periodic resumable checkpoint.
                if (step + 1) % tcfg.save_interval == 0 or step + 1 == tcfg.max_steps:
                    self.save(step + 1)

                step += 1
        except KeyboardInterrupt:
            interrupted = True
            if self.is_main:
                log.warning("Interrupted at step %d, saving checkpoint...", self.state.step)
            if self.state.step > 0:
                self.save(self.state.step)

        # Final export + sample completions.
        final_step = self.state.step
        final_dir = self.export(self.output_dir / "model", step=final_step)
        barrier_if_distributed()
        if self.is_main:
            self._write_samples(final_dir)
            summary = {
                "final_step": final_step,
                "tokens_seen": self.state.tokens_seen,
                "best_val_loss": self.state.best_val_loss,
                "interrupted": interrupted,
                "wall_time_seconds": time.time() - self.started_at,
                "world_size": self.world_size,
                "tp_size": self.groups.tp_size,
                "pp_size": self.groups.pp_size,
                "dp_size": self.groups.dp_size,
                "backend": self.pcfg.data_parallel_backend,
                "precision": self.precision,
            }
            (self.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            log.info(
                "Training complete | step %d | tokens %.2fM | best val loss %.4f | exported model to %s",
                final_step,
                self.state.tokens_seen / 1e6,
                self.state.best_val_loss,
                final_dir,
            )
        self.metrics.close()
        barrier_if_distributed()
        return {
            "step": final_step,
            "tokens_seen": self.state.tokens_seen,
            "best_val_loss": self.state.best_val_loss,
        }
