"""Transformer building blocks (Megatron-LM / Llama style, pure PyTorch).

* Pre-norm RMSNorm
* Rotary position embeddings (RoPE, NeoX/rotate-half convention)
* Causal grouped-query attention with optional KV cache
* SwiGLU feed-forward network
* All projections are tensor-parallel aware (see ``forgelm.parallel.layers``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import cast

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from forgelm.config import ModelConfig
from forgelm.parallel.layers import ColumnParallelLinear, RowParallelLinear

# (k_cache, v_cache) pair for one layer: [batch, local_kv_heads, max_cache_len, head_dim]
KVCache = tuple[torch.Tensor, torch.Tensor]


class RMSNorm(nn.Module):
    """Root-mean-square layer normalisation with a learnable per-channel scale.

    Computes ``x / sqrt(mean(x^2) + eps) * weight`` in float32 for numerical
    stability, then casts back to the input dtype.
    """

    def __init__(self, hidden_size: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f = x.to(torch.float32)
        out = F.rms_norm(x_f, (self.hidden_size,), self.weight.to(torch.float32), self.eps)
        return out.to(orig_dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply RoPE to ``x`` of shape ``[B, H, S, head_dim]``.

    ``cos``/``sin`` have shape ``[1, 1, S, head_dim // 2]``. The rotation uses
    the split-half convention (identical to HF Llama and Megatron Core):

        out[:d/2] = x[:d/2] * cos - x[d/2:] * sin
        out[d/2:] = x[d/2:] * cos + x[:d/2] * sin
    """

    orig_dtype = x.dtype
    x_f = x.to(torch.float32)
    cos_f = cos.to(torch.float32)
    sin_f = sin.to(torch.float32)
    x1, x2 = x_f.chunk(2, dim=-1)
    rotated = torch.cat((x1 * cos_f - x2 * sin_f, x2 * cos_f + x1 * sin_f), dim=-1)
    return rotated.to(orig_dtype)


class RotaryEmbedding(nn.Module):
    """Precomputed cos/sin tables for RoPE up to ``max_seq_len``."""

    def __init__(self, head_dim: int, max_seq_len: int, theta: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError("head_dim must be even for RoPE")
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.theta = theta
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        positions = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)  # [S, D/2]
        self.register_buffer("cos_cached", freqs.cos(), persistent=False)
        self.register_buffer("sin_cached", freqs.sin(), persistent=False)

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, start_pos: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        seq_len = q.shape[-2]
        end = start_pos + seq_len
        if end > self.max_seq_len:
            raise ValueError(f"sequence length {end} exceeds RoPE cache size {self.max_seq_len}")
        cos_cached = cast(torch.Tensor, self.cos_cached)
        sin_cached = cast(torch.Tensor, self.sin_cached)
        cos = cos_cached[start_pos:end].to(device=q.device, dtype=q.dtype)[None, None, :, :]
        sin = sin_cached[start_pos:end].to(device=q.device, dtype=q.dtype)[None, None, :, :]
        return apply_rotary(q, cos, sin), apply_rotary(k, cos, sin)


@dataclass
class LayerParallelArgs:
    """Tensor-parallel wiring passed down to every layer."""

    tp_group: dist.ProcessGroup | None = None
    tp_size: int = 1
    tp_rank: int = 0


class Attention(nn.Module):
    """Multi-head / grouped-query causal self-attention with RoPE and KV cache."""

    def __init__(self, config: ModelConfig, parallel: LayerParallelArgs) -> None:
        super().__init__()
        assert config.n_kv_heads is not None
        tp_group, tp_size, tp_rank = parallel.tp_group, parallel.tp_size, parallel.tp_rank
        if config.n_heads % tp_size != 0:
            raise ValueError(f"n_heads ({config.n_heads}) must be divisible by tp_size ({tp_size})")
        if config.n_kv_heads % tp_size != 0:
            raise ValueError(f"n_kv_heads ({config.n_kv_heads}) must be divisible by tp_size ({tp_size})")

        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.local_n_heads = config.n_heads // tp_size
        self.local_n_kv_heads = config.n_kv_heads // tp_size
        self.dropout = config.dropout
        output_std = config.init_std / math.sqrt(2.0 * config.n_layers)

        self.q_proj = ColumnParallelLinear(
            config.d_model,
            config.n_heads * self.head_dim,
            tp_group=tp_group,
            tp_size=tp_size,
            tp_rank=tp_rank,
            init_std=config.init_std,
        )
        self.k_proj = ColumnParallelLinear(
            config.d_model,
            config.n_kv_heads * self.head_dim,
            tp_group=tp_group,
            tp_size=tp_size,
            tp_rank=tp_rank,
            init_std=config.init_std,
        )
        self.v_proj = ColumnParallelLinear(
            config.d_model,
            config.n_kv_heads * self.head_dim,
            tp_group=tp_group,
            tp_size=tp_size,
            tp_rank=tp_rank,
            init_std=config.init_std,
        )
        self.o_proj = RowParallelLinear(
            config.d_model,
            config.d_model,
            tp_group=tp_group,
            tp_size=tp_size,
            tp_rank=tp_rank,
            init_std=output_std,
        )
        self.rotary = RotaryEmbedding(self.head_dim, config.max_seq_len, config.rope_theta)

    def forward(
        self,
        x: torch.Tensor,
        start_pos: int = 0,
        kv_cache: KVCache | None = None,
    ) -> torch.Tensor:
        batch, seq_len, _ = x.shape

        q = self.q_proj(x).view(batch, seq_len, self.local_n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, seq_len, self.local_n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, seq_len, self.local_n_kv_heads, self.head_dim).transpose(1, 2)

        q, k = self.rotary(q, k, start_pos=start_pos)

        total_len = seq_len
        if kv_cache is not None:
            k_cache, v_cache = kv_cache
            end = start_pos + seq_len
            if end > k_cache.shape[2]:
                raise ValueError(f"KV cache overflow: need {end} positions, cache holds {k_cache.shape[2]}")
            k_cache[:, :, start_pos:end] = k
            v_cache[:, :, start_pos:end] = v
            k = k_cache[:, :, :end]
            v = v_cache[:, :, :end]
            total_len = end

        # Expand KV heads to query-head groups when using GQA.
        if self.local_n_kv_heads != self.local_n_heads:
            repeats = self.local_n_heads // self.local_n_kv_heads
            k_attn = k.repeat_interleave(repeats, dim=1)
            v_attn = v.repeat_interleave(repeats, dim=1)
        else:
            k_attn, v_attn = k, v

        attn_mask: torch.Tensor | None = None
        is_causal = False
        if seq_len > 1:
            if start_pos == 0:
                is_causal = True
            else:
                # Cached decoding with >1 new tokens: query i may attend keys <= start_pos + i.
                attn_mask = torch.ones(seq_len, total_len, dtype=torch.bool, device=x.device).tril(
                    diagonal=start_pos
                )

        y = F.scaled_dot_product_attention(
            q,
            k_attn,
            v_attn,
            attn_mask=attn_mask,
            is_causal=is_causal,
            dropout_p=self.dropout if self.training else 0.0,
        )
        # [B, local_heads, S, head_dim] -> [B, S, local_heads * head_dim] (sharded hidden dim)
        y = y.transpose(1, 2).contiguous().view(batch, seq_len, self.local_n_heads * self.head_dim)
        return self.o_proj(y)


class MLP(nn.Module):
    """SwiGLU feed-forward network: ``down(silu(gate(x)) * up(x))``."""

    def __init__(self, config: ModelConfig, parallel: LayerParallelArgs) -> None:
        super().__init__()
        assert config.d_ff is not None
        output_std = config.init_std / math.sqrt(2.0 * config.n_layers)
        self.gate_proj = ColumnParallelLinear(
            config.d_model,
            config.d_ff,
            tp_group=parallel.tp_group,
            tp_size=parallel.tp_size,
            tp_rank=parallel.tp_rank,
            init_std=config.init_std,
        )
        self.up_proj = ColumnParallelLinear(
            config.d_model,
            config.d_ff,
            tp_group=parallel.tp_group,
            tp_size=parallel.tp_size,
            tp_rank=parallel.tp_rank,
            init_std=config.init_std,
        )
        self.down_proj = RowParallelLinear(
            config.d_ff,
            config.d_model,
            tp_group=parallel.tp_group,
            tp_size=parallel.tp_size,
            tp_rank=parallel.tp_rank,
            init_std=output_std,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TransformerBlock(nn.Module):
    """Pre-norm decoder block: attention residual + MLP residual."""

    def __init__(self, config: ModelConfig, layer_idx: int, parallel: LayerParallelArgs) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.input_layernorm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.attention = Attention(config, parallel)
        self.post_attention_layernorm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.mlp = MLP(config, parallel)
        self.resid_dropout = nn.Dropout(config.dropout) if config.dropout > 0 else nn.Identity()

    def forward(
        self,
        hidden: torch.Tensor,
        start_pos: int = 0,
        kv_cache: KVCache | None = None,
    ) -> torch.Tensor:
        attn_out = self.attention(self.input_layernorm(hidden), start_pos=start_pos, kv_cache=kv_cache)
        hidden = hidden + self.resid_dropout(attn_out)
        mlp_out = self.mlp(self.post_attention_layernorm(hidden))
        hidden = hidden + self.resid_dropout(mlp_out)
        return hidden


def allocate_kv_cache(
    layers: nn.ModuleDict | nn.ModuleList,
    batch_size: int,
    max_cache_len: int,
    *,
    device: torch.device | str,
    dtype: torch.dtype,
) -> list[KVCache]:
    """Allocate per-layer KV cache tensors for single-process (pp_size == 1) inference."""

    caches: list[KVCache] = []
    blocks = layers.values() if isinstance(layers, nn.ModuleDict) else layers
    for block in blocks:
        assert isinstance(block, TransformerBlock)
        attn = block.attention
        shape = (batch_size, attn.local_n_kv_heads, max_cache_len, attn.head_dim)
        k = torch.zeros(shape, device=device, dtype=dtype)
        v = torch.zeros(shape, device=device, dtype=dtype)
        caches.append((k, v))
    return caches
