"""Typed, validated configuration for ForgeLM.

All run-time knobs live in a single YAML file validated by pydantic. Invalid
combinations (e.g. ``d_model`` not divisible by ``tp_size``) fail fast with a
clear error *before* any process group or model is built.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, model_validator

Precision = Literal["auto", "fp32", "bf16", "fp16"]
ParallelBackend = Literal["ddp", "fsdp2"]
PipelineScheduleName = Literal["gpipe", "1f1b"]


class StrictConfig(BaseModel):
    """Base model that rejects unknown keys (typo-proof configs)."""

    model_config = ConfigDict(extra="forbid", validate_assignment=False)


def default_ffn_dim(d_model: int) -> int:
    """SwiGLU hidden size: 8/3 * d_model rounded up to a multiple of 64."""

    raw = int(8 * d_model / 3)
    return ((raw + 63) // 64) * 64


class ModelConfig(StrictConfig):
    """Architecture of the decoder-only transformer."""

    vocab_size: int = 4096
    d_model: int = 384
    n_layers: int = 6
    n_heads: int = 6
    n_kv_heads: int | None = None
    d_ff: int | None = None
    max_seq_len: int = 512
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    dropout: float = 0.0
    tie_embeddings: bool = True
    init_std: float = 0.02
    use_gradient_checkpointing: bool = False

    @model_validator(mode="after")
    def _validate_and_fill(self) -> ModelConfig:
        if self.n_kv_heads is None:
            self.n_kv_heads = self.n_heads
        if self.d_ff is None:
            self.d_ff = default_ffn_dim(self.d_model)

        if self.vocab_size < 2:
            raise ValueError("vocab_size must be >= 2")
        if self.d_model < 1 or self.n_layers < 1 or self.n_heads < 1:
            raise ValueError("d_model, n_layers and n_heads must be positive")
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})")
        if self.n_kv_heads > self.n_heads:
            raise ValueError("n_kv_heads cannot exceed n_heads")
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim ({self.head_dim}) must be even for RoPE")
        if self.d_ff < 1:
            raise ValueError("d_ff must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if self.max_seq_len < 1:
            raise ValueError("max_seq_len must be positive")
        return self

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def kv_group_size(self) -> int:
        """Number of query heads sharing one KV head."""

        assert self.n_kv_heads is not None
        return self.n_heads // self.n_kv_heads

    def num_parameters(self) -> int:
        """Analytic parameter count of the *full* (unsharded) model."""

        d, v, ff = self.d_model, self.vocab_size, self.d_ff
        assert self.n_kv_heads is not None and ff is not None
        embed = v * d
        head = 0 if self.tie_embeddings else v * d
        qkv = d * (self.n_heads * self.head_dim) + 2 * d * (self.n_kv_heads * self.head_dim)
        attn_out = self.n_heads * self.head_dim * d
        mlp = 3 * d * ff
        norms = 2 * d  # per-layer pre-attention + pre-MLP RMSNorm
        return embed + head + self.n_layers * (qkv + attn_out + mlp + norms) + d


class ParallelConfig(StrictConfig):
    """Parallelism strategy. ``dp_size = world_size / (tp * pp)`` is derived at runtime."""

    tensor_parallel_size: int = 1
    pipeline_parallel_size: int = 1
    data_parallel_backend: ParallelBackend = "ddp"
    pipeline_schedule: PipelineScheduleName = "1f1b"
    fsdp_mixed_precision: bool = True
    fsdp_cpu_offload: bool = False

    @model_validator(mode="after")
    def _validate(self) -> ParallelConfig:
        if self.tensor_parallel_size < 1 or self.pipeline_parallel_size < 1:
            raise ValueError("tensor_parallel_size and pipeline_parallel_size must be >= 1")
        if (
            self.pipeline_parallel_size > 1
            and self.pipeline_schedule == "gpipe"
            and self.tensor_parallel_size > 4
        ):
            raise ValueError("refusing >4-way TP with GPipe: microbatch activation memory would explode")
        return self


class TrainConfig(StrictConfig):
    """Optimisation, logging and checkpointing schedule."""

    seed: int = 42
    max_steps: int = 1000
    global_batch_size: int = 32
    micro_batch_size: int = 8
    seq_len: int = 256
    lr: float = 3e-4
    min_lr: float = 3e-5
    warmup_steps: int = 100
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    adam_eps: float = 1e-8
    grad_clip: float = 1.0
    precision: Precision = "auto"
    eval_interval: int = 100
    eval_iters: int = 20
    log_interval: int = 10
    save_interval: int = 250
    keep_last_k: int = 2
    output_dir: str = "runs/default"
    resume: bool = True
    tensorboard: bool = False
    wandb_project: str | None = None
    compile: bool = False
    deterministic: bool = False
    log_gpu_memory: bool = True

    @model_validator(mode="after")
    def _validate(self) -> TrainConfig:
        if self.max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        if self.micro_batch_size < 1:
            raise ValueError("micro_batch_size must be >= 1")
        if self.global_batch_size < self.micro_batch_size:
            raise ValueError("global_batch_size must be >= micro_batch_size")
        if self.global_batch_size % self.micro_batch_size != 0:
            raise ValueError("global_batch_size must be divisible by micro_batch_size")
        if self.lr <= 0 or self.min_lr < 0:
            raise ValueError("lr must be > 0 and min_lr >= 0")
        if self.save_interval < 1 or self.eval_interval < 1 or self.log_interval < 1:
            raise ValueError("save_interval, eval_interval and log_interval must be >= 1")
        if self.keep_last_k < 1:
            raise ValueError("keep_last_k must be >= 1")
        return self


class DataConfig(StrictConfig):
    """Memory-mapped token shards produced by ``forgelm-prepare``."""

    train_bin: str
    val_bin: str
    tokenizer_path: str | None = None
    dtype: Literal["uint16", "uint32"] = "uint16"
    eos_token_id: int | None = None


class Config(StrictConfig):
    """Root experiment configuration."""

    model: ModelConfig
    train: TrainConfig
    parallel: ParallelConfig = ParallelConfig()
    data: DataConfig | None = None

    @model_validator(mode="after")
    def _cross_validate(self) -> Config:
        t, m, p = self.train, self.model, self.parallel
        if t.seq_len > m.max_seq_len:
            raise ValueError(f"train.seq_len ({t.seq_len}) exceeds model.max_seq_len ({m.max_seq_len})")
        tp, pp = p.tensor_parallel_size, p.pipeline_parallel_size
        if m.d_model % tp != 0:
            raise ValueError(f"model.d_model ({m.d_model}) must be divisible by tp_size ({tp})")
        if m.n_heads % tp != 0:
            raise ValueError(f"model.n_heads ({m.n_heads}) must be divisible by tp_size ({tp})")
        assert m.n_kv_heads is not None and m.d_ff is not None
        if m.n_kv_heads % tp != 0:
            raise ValueError(
                f"model.n_kv_heads ({m.n_kv_heads}) must be divisible by tp_size ({tp}); "
                "KV-head replication is not implemented"
            )
        if m.d_ff % tp != 0:
            raise ValueError(f"model.d_ff ({m.d_ff}) must be divisible by tp_size ({tp})")
        if pp > 1:
            if m.tie_embeddings:
                raise ValueError("model.tie_embeddings must be False when pipeline_parallel_size > 1")
            if m.n_layers < pp:
                raise ValueError(f"model.n_layers ({m.n_layers}) must be >= pipeline_parallel_size ({pp})")
        if pp > 1 and self.train.micro_batch_size > 64:
            raise ValueError("micro_batch_size > 64 with pipeline parallelism is not supported")
        if p.data_parallel_backend == "fsdp2" and (tp > 1 or pp > 1):
            raise ValueError(
                "data_parallel_backend='fsdp2' is supported only with tensor_parallel_size == 1 "
                "and pipeline_parallel_size == 1 (use 'ddp' for TP/PP configurations)"
            )
        if t.precision == "fp16" and t.deterministic:
            raise ValueError("fp16 + deterministic is not supported by cuBLAS")
        return self

    def fingerprint(self) -> str:
        """Stable hash of the config (used to validate checkpoint compatibility)."""

        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    def to_yaml(self, path: str | Path) -> None:
        Path(path).write_text(yaml.safe_dump(self.model_dump(mode="json"), sort_keys=False), encoding="utf-8")


def load_config(path: str | Path) -> Config:
    """Load and validate a YAML config file."""

    raw: Any = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Config file {path} must contain a YAML mapping")
    return Config.model_validate(raw)


def microbatch_plan(global_batch_size: int, micro_batch_size: int, dp_size: int) -> int:
    """Return the number of gradient-accumulation microbatches per optimizer step.

    ``global_batch_size = micro_batch_size * dp_size * grad_accum_steps``
    (pipeline stages share the same microbatches, so PP does not change this).
    """

    per_step = micro_batch_size * dp_size
    if global_batch_size % per_step != 0:
        raise ValueError(
            f"global_batch_size ({global_batch_size}) must be divisible by "
            f"micro_batch_size * dp_size ({micro_batch_size} * {dp_size} = {per_step})"
        )
    grad_accum = global_batch_size // per_step
    if grad_accum < 1:
        raise ValueError("grad_accum_steps must be >= 1")
    return grad_accum


def resolve_precision(precision: Precision, device_type: str) -> Precision:
    """Resolve the compute precision actually used on ``device_type``.

    * CPU always computes in fp32 (mixed-precision autocast is CUDA-only here).
    * ``auto`` on CUDA selects bf16 (Ampere and newer; T4-class GPUs should set
      ``fp16`` explicitly, which the trainer checks and reports).
    """

    if device_type != "cuda":
        return "fp32"
    if precision == "auto":
        return "bf16"
    return precision


def cosine_lr(step: int, *, lr: float, min_lr: float, warmup_steps: int, max_steps: int) -> float:
    """Linear warmup followed by cosine decay to ``min_lr``."""

    if step < warmup_steps:
        return lr * float(step + 1) / float(max(1, warmup_steps))
    if step >= max_steps:
        return min_lr
    progress = (step - warmup_steps) / float(max(1, max_steps - warmup_steps))
    return min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * progress))
