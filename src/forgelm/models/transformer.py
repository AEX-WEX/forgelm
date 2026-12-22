"""The GPT model with tensor- and pipeline-parallel support.

A model instance owns only the layers assigned to the current pipeline stage:

* stage 0: token embedding (+ dropout)
* every stage: ``layers[layer_start:layer_end]``
* last stage: final RMSNorm + vocabulary projection (LM head)

Pipeline schedules (see ``forgelm.parallel.pipeline``) call ``embed``,
``forward_layers`` and ``compute_logits`` directly on the appropriate stages.
For ``pp_size == 1`` the convenience ``forward(input_ids, labels)`` runs the
whole model.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from forgelm.config import ModelConfig
from forgelm.models.layers import LayerParallelArgs, RMSNorm, TransformerBlock
from forgelm.parallel.layers import ColumnParallelLinear, VocabParallelEmbedding, gather_from_tp_region
from forgelm.parallel.mappings import ParallelGroups


def compute_stage_layer_bounds(n_layers: int, pp_size: int, pp_rank: int) -> tuple[int, int]:
    """Contiguous, balanced layer split across pipeline stages.

    Extra layers (when ``n_layers`` is not divisible by ``pp_size``) go to the
    earliest stages.
    """

    if pp_size < 1 or not 0 <= pp_rank < pp_size:
        raise ValueError(f"invalid pp_rank={pp_rank} for pp_size={pp_size}")
    if n_layers < pp_size:
        raise ValueError(f"n_layers ({n_layers}) must be >= pp_size ({pp_size})")
    base, remainder = divmod(n_layers, pp_size)
    start = pp_rank * base + min(pp_rank, remainder)
    count = base + (1 if pp_rank < remainder else 0)
    return start, start + count


@dataclass
class ModelOutput:
    logits: torch.Tensor | None = None
    loss: torch.Tensor | None = None


class GPTModel(nn.Module):
    """Decoder-only transformer for one pipeline stage (the full model if pp_size == 1)."""

    def __init__(
        self,
        config: ModelConfig,
        *,
        tp_group: dist.ProcessGroup | None = None,
        tp_size: int = 1,
        tp_rank: int = 0,
        pp_rank: int = 0,
        pp_size: int = 1,
    ) -> None:
        super().__init__()
        self.config = config
        self.tp_group = tp_group
        self.tp_size = tp_size
        self.tp_rank = tp_rank
        self.pp_rank = pp_rank
        self.pp_size = pp_size
        self.is_first_stage = pp_rank == 0
        self.is_last_stage = pp_rank == pp_size - 1
        self.gradient_checkpointing = config.use_gradient_checkpointing

        if pp_size > 1 and config.tie_embeddings:
            raise ValueError("tie_embeddings must be False when pipeline parallelism is enabled")
        assert config.n_kv_heads is not None and config.d_ff is not None
        for name, value in (
            ("d_model", config.d_model),
            ("n_heads", config.n_heads),
            ("n_kv_heads", config.n_kv_heads),
            ("d_ff", config.d_ff),
        ):
            if value % tp_size != 0:
                raise ValueError(f"model {name} ({value}) must be divisible by tp_size ({tp_size})")

        self.vocab_size = config.vocab_size
        padded_vocab = math.ceil(config.vocab_size / tp_size) * tp_size
        self.padded_vocab_size = padded_vocab

        parallel = LayerParallelArgs(tp_group=tp_group, tp_size=tp_size, tp_rank=tp_rank)
        self.layer_start, self.layer_end = compute_stage_layer_bounds(config.n_layers, pp_size, pp_rank)

        self.embedding: VocabParallelEmbedding | None = None
        self.embed_dropout: nn.Module | None = None
        if self.is_first_stage:
            self.embedding = VocabParallelEmbedding(
                config.vocab_size,
                config.d_model,
                tp_group=tp_group,
                tp_size=tp_size,
                tp_rank=tp_rank,
                init_std=config.init_std,
            )
            self.embed_dropout = nn.Dropout(config.dropout) if config.dropout > 0 else nn.Identity()

        # Layers are keyed by their *global* index so state-dict names are unique
        # across pipeline stages (``layers.2.*`` always means layer 2) and
        # consolidation / resharding can merge stage shards without collisions.
        self.layers = nn.ModuleDict(
            {
                str(idx): TransformerBlock(config, layer_idx=idx, parallel=parallel)
                for idx in range(self.layer_start, self.layer_end)
            }
        )

        self.final_layernorm: RMSNorm | None = None
        self.output_layer: ColumnParallelLinear | None = None
        if self.is_last_stage:
            self.final_layernorm = RMSNorm(config.d_model, eps=config.norm_eps)
            output_std = config.init_std / math.sqrt(2.0 * config.n_layers)
            self.output_layer = ColumnParallelLinear(
                config.d_model,
                padded_vocab,
                tp_group=tp_group,
                tp_size=tp_size,
                tp_rank=tp_rank,
                init_std=output_std,
            )
            if self.is_first_stage and config.tie_embeddings:
                assert self.embedding is not None
                self.output_layer.weight = self.embedding.weight

    # ------------------------------------------------------------------ forward parts
    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        if not self.is_first_stage or self.embedding is None:
            raise RuntimeError("embed() may only be called on the first pipeline stage")
        hidden = self.embedding(input_ids)
        assert self.embed_dropout is not None
        return self.embed_dropout(hidden)

    def forward_layers(
        self,
        hidden: torch.Tensor,
        *,
        start_pos: int = 0,
        kv_cache: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> torch.Tensor:
        for local_idx, block in enumerate(self.layers.values()):
            cache = kv_cache[local_idx] if kv_cache is not None else None
            if self.gradient_checkpointing and self.training and cache is None:
                hidden = checkpoint(block, hidden, start_pos, None, use_reentrant=False)
            else:
                hidden = block(hidden, start_pos=start_pos, kv_cache=cache)
        return hidden

    def iter_layers(self) -> list[TransformerBlock]:
        """Blocks owned by this stage, in forward order."""

        return [block for block in self.layers.values() if isinstance(block, TransformerBlock)]

    def compute_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        if not self.is_last_stage or self.final_layernorm is None or self.output_layer is None:
            raise RuntimeError("compute_logits() may only be called on the last pipeline stage")
        hidden = self.final_layernorm(hidden)
        logits = self.output_layer(hidden)
        if self.tp_size > 1:
            logits = gather_from_tp_region(logits, self.tp_group, dim=-1)
        return logits[..., : self.vocab_size]

    @staticmethod
    def compute_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Mean next-token cross-entropy. ``labels == -100`` positions are ignored."""

        vocab = logits.shape[-1]
        return F.cross_entropy(
            logits.reshape(-1, vocab).float(),
            labels.reshape(-1),
            ignore_index=-100,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
        *,
        start_pos: int = 0,
        kv_cache: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        return_logits: bool = True,
    ) -> ModelOutput:
        """Full-model forward (``pp_size == 1`` only)."""

        if self.pp_size > 1:
            raise RuntimeError(
                "forward() is only valid for pp_size == 1; pipeline stages use embed/forward_layers/compute_logits"
            )
        hidden = self.embed(input_ids)
        hidden = self.forward_layers(hidden, start_pos=start_pos, kv_cache=kv_cache)
        logits = self.compute_logits(hidden)
        loss = self.compute_loss(logits, labels) if labels is not None else None
        return ModelOutput(logits=logits if return_logits or labels is None else None, loss=loss)

    # ------------------------------------------------------------------ introspection
    def num_parameters(self, *, trainable_only: bool = False) -> int:
        """Number of parameters materialised on this rank (local shard)."""

        return sum(p.numel() for p in self.parameters() if (p.requires_grad or not trainable_only))

    def layer_indices(self) -> range:
        return range(self.layer_start, self.layer_end)

    def extra_repr(self) -> str:
        return (
            f"vocab={self.vocab_size}, padded_vocab={self.padded_vocab_size}, "
            f"layers=[{self.layer_start},{self.layer_end}), pp={self.pp_rank}/{self.pp_size}, "
            f"tp={self.tp_rank}/{self.tp_size}, params_local={self.num_parameters():,}"
        )


def build_model(config: ModelConfig, groups: ParallelGroups) -> GPTModel:
    """Instantiate the pipeline stage owned by this rank."""

    return GPTModel(
        config,
        tp_group=groups.tp_group,
        tp_size=groups.tp_size,
        tp_rank=groups.tp_rank,
        pp_rank=groups.pp_rank,
        pp_size=groups.pp_size,
    )
