"""ForgeLM: a production-grade distributed LLM training stack in pure PyTorch.

Highlights
----------
* Megatron-style transformer (RMSNorm, RoPE, SwiGLU, grouped-query attention).
* Tensor parallelism (column/row-parallel linear layers, vocab-parallel embedding).
* Pipeline parallelism (GPipe and 1F1B schedules, non-interleaved).
* Data parallelism via DDP or FSDP2 (ZeRO-3-style sharded parameters).
* Sharded/consolidated checkpointing, resumable training, evaluation and serving.
"""

from __future__ import annotations

__version__ = "0.1.0"

from forgelm.config import Config, ModelConfig, ParallelConfig, TrainConfig

__all__ = ["Config", "ModelConfig", "ParallelConfig", "TrainConfig", "__version__"]
