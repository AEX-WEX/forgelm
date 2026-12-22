"""Checkpointing for sharded models.

Two checkpoint formats are supported:

* **Consolidated** (TP/PP/DDP): rank 0 stores a single full ``model.pt`` with
  ``['V, d]`` / ``[out, in]`` tensors that any single-process inference server
  can load. Each rank stores its local optimizer shard in ``optim/rank_XXX.pt``.
* **FSDP2**: parameters and optimizer state are stored sharded with PyTorch
  Distributed Checkpoint (``dcp/``), plus a consolidated ``model.pt`` export on
  rank 0 for inference/serving.

Consolidation rules per parameter kind:
    column-parallel  -> gather along dim 0
    row-parallel     -> gather along dim 1
    vocab-parallel   -> gather along dim 0, trim padding to ``vocab_size``
    replicated       -> keep as-is
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import torch
import torch.distributed as dist
import torch.nn as nn

from forgelm.models.transformer import GPTModel
from forgelm.parallel.layers import ColumnParallelLinear, RowParallelLinear, VocabParallelEmbedding
from forgelm.parallel.mappings import ParallelGroups

try:  # FSDP2 is available in torch >= 2.6
    from torch.distributed.fsdp import FSDPModule
except Exception:  # pragma: no cover - very old torch
    FSDPModule = None  # type: ignore[assignment,misc]

MODEL_FILE = "model.pt"
META_FILE = "meta.pt"
CONFIG_FILE = "config.json"
TOKENIZER_FILE = "tokenizer.json"
OPTIM_DIR = "optim"
DCP_DIR = "dcp"
LATEST_FILE = "latest.txt"

ShardKind = Literal["replicated", "column", "row", "vocab"]


@dataclass(frozen=True)
class ParamSpec:
    kind: ShardKind
    trim_vocab: bool = False


def is_fsdp2_module(module: nn.Module) -> bool:
    return FSDPModule is not None and isinstance(module, FSDPModule)


def unwrap_model(model: nn.Module) -> nn.Module:
    """Strip DDP / torch.compile wrappers to reach the underlying ``GPTModel``."""

    from torch.nn.parallel import DistributedDataParallel

    if isinstance(model, DistributedDataParallel):
        model = model.module
    if hasattr(model, "_orig_mod"):
        model = model._orig_mod  # type: ignore[assignment]
    return model


def module_shard_specs(model: nn.Module) -> dict[str, ParamSpec]:
    """Map every parameter name in ``model.state_dict()`` to its sharding rule."""

    specs: dict[str, ParamSpec] = {}
    for mod_name, module in model.named_modules():
        for p_name, _ in module.named_parameters(recurse=False):
            full_name = f"{mod_name}.{p_name}" if mod_name else p_name
            if isinstance(module, VocabParallelEmbedding):
                specs[full_name] = ParamSpec("vocab", trim_vocab=True)
            elif isinstance(module, ColumnParallelLinear):
                specs[full_name] = ParamSpec("column", trim_vocab=(mod_name == "output_layer"))
            elif isinstance(module, RowParallelLinear):
                specs[full_name] = ParamSpec("row" if p_name == "weight" else "replicated")
            else:
                specs[full_name] = ParamSpec("replicated")
    return specs


def _gather_along_dim(tensor: torch.Tensor, dim: int, group: dist.ProcessGroup) -> torch.Tensor:
    world = dist.get_world_size(group)
    local = tensor.contiguous()
    parts = [torch.empty_like(local) for _ in range(world)]
    dist.all_gather(parts, local, group=group)
    return torch.cat(parts, dim=dim)


def consolidate_state_dict(model: nn.Module, groups: ParallelGroups) -> dict[str, torch.Tensor]:
    """Assemble a full (TP/PP-unsharded) state dict in CPU memory on every rank."""

    model = unwrap_model(model)
    specs = module_shard_specs(model)
    local_state: dict[str, torch.Tensor] = {}
    for name, tensor in model.state_dict().items():
        spec = specs.get(name, ParamSpec("replicated"))
        t = tensor.detach()
        if groups.tp_size > 1 and groups.tp_group is not None:
            if spec.kind in ("column", "vocab"):
                t = _gather_along_dim(t, 0, groups.tp_group)
            elif spec.kind == "row":
                t = _gather_along_dim(t, 1, groups.tp_group)
        if spec.trim_vocab and t.shape[0] > model.vocab_size:
            t = t[: model.vocab_size]
        local_state[name] = t.to("cpu").clone()

    if groups.pp_size > 1 and groups.pp_group is not None and dist.is_initialized():
        gathered: list[dict[str, torch.Tensor] | None] = [None] * groups.pp_size
        dist.all_gather_object(gathered, local_state, group=groups.pp_group)
        merged: dict[str, torch.Tensor] = {}
        for part in gathered:
            if part is None:
                continue
            for name, tensor in part.items():
                merged.setdefault(name, tensor)
        local_state = merged
    return local_state


def load_consolidated_state_dict(
    model: nn.Module,
    full_state: dict[str, torch.Tensor],
    groups: ParallelGroups,
    *,
    strict: bool = True,
) -> None:
    """Slice a full state dict into this rank's TP/PP shards and copy it in-place."""

    unwrapped = unwrap_model(model)
    if not isinstance(unwrapped, GPTModel):
        raise TypeError(f"load_consolidated_state_dict expects a GPTModel, got {type(unwrapped).__name__}")
    local_state = unwrapped.state_dict()
    specs = module_shard_specs(unwrapped)
    missing = [name for name in local_state if name not in full_state]
    if strict and missing:
        raise KeyError(f"Checkpoint is missing {len(missing)} parameter(s), e.g. {missing[:5]}")
    if groups.world_size == 1:
        unexpected = [name for name in full_state if name not in local_state]
        if unexpected:
            raise KeyError(f"Checkpoint has {len(unexpected)} unexpected parameter(s), e.g. {unexpected[:5]}")

    tp_size, tp_rank = groups.tp_size, groups.tp_rank
    with torch.no_grad():
        for name, param in local_state.items():
            if name not in full_state:
                continue
            full = full_state[name]
            spec = specs.get(name, ParamSpec("replicated"))
            if spec.kind == "column":
                chunk = full.chunk(tp_size, dim=0)[tp_rank]
            elif spec.kind == "row":
                chunk = full.chunk(tp_size, dim=1)[tp_rank]
            elif spec.kind == "vocab":
                padded_vocab = unwrapped.padded_vocab_size
                if full.shape[0] < padded_vocab:
                    padding = padded_vocab - full.shape[0]
                    padding_tensor = torch.zeros(
                        (padding, *full.shape[1:]), dtype=full.dtype, device=full.device
                    )
                    full = torch.cat([full, padding_tensor], dim=0)
                elif full.shape[0] > padded_vocab:
                    full = full[:padded_vocab]
                chunk = full.chunk(tp_size, dim=0)[tp_rank]
            else:
                chunk = full
            if chunk.shape != param.shape:
                raise ValueError(
                    f"Shape mismatch for {name}: checkpoint slice {tuple(chunk.shape)} vs local {tuple(param.shape)}"
                )
            param.copy_(chunk.to(device=param.device, dtype=param.dtype))


# --------------------------------------------------------------------------- save / load training checkpoints
def _fsdp_state_dicts(model: nn.Module, optimizer: torch.optim.Optimizer | None) -> dict[str, Any]:
    from torch.distributed.checkpoint.state_dict import get_model_state_dict, get_optimizer_state_dict

    state: dict[str, Any] = {"model": get_model_state_dict(model)}
    if optimizer is not None:
        state["optimizer"] = get_optimizer_state_dict(model, optimizer)
    return state


def save_checkpoint(
    ckpt_dir: str | Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    groups: ParallelGroups,
    step: int,
    meta: dict[str, Any],
    consolidated_state: dict[str, torch.Tensor] | None = None,
) -> Path:
    """Save a resumable checkpoint directory (rank-synchronised)."""

    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    fsdp_active = is_fsdp2_module(model)

    if fsdp_active:
        import torch.distributed.checkpoint as dcp
        from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict

        state = _fsdp_state_dicts(model, optimizer)
        dcp.save(state, checkpoint_id=str(ckpt_dir / DCP_DIR))

        # Consolidated export for single-process inference.
        options = StateDictOptions(full_state_dict=True, cpu_offload=True)
        full = get_model_state_dict(model, options=options)
        if groups.global_rank == 0:
            torch.save(
                {"model": {k: cast(torch.Tensor, v).detach().cpu().clone() for k, v in full.items()}},
                ckpt_dir / MODEL_FILE,
            )
    else:
        if consolidated_state is None:
            consolidated_state = consolidate_state_dict(model, groups)
        if groups.global_rank == 0:
            torch.save({"model": consolidated_state, "step": step}, ckpt_dir / MODEL_FILE)
        if optimizer is not None:
            optim_dir = ckpt_dir / OPTIM_DIR
            optim_dir.mkdir(exist_ok=True)
            torch.save(
                {"optimizer": optimizer.state_dict()},
                optim_dir / f"rank_{groups.global_rank:03d}.pt",
            )

    if groups.global_rank == 0:
        torch.save(meta, ckpt_dir / META_FILE)
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
    return ckpt_dir


def load_checkpoint(
    ckpt_dir: str | Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    groups: ParallelGroups,
) -> dict[str, Any]:
    """Restore model + optimizer state from a checkpoint directory. Returns metadata."""

    ckpt_dir = Path(ckpt_dir)
    meta_path = ckpt_dir / META_FILE
    if not meta_path.is_file():
        raise FileNotFoundError(f"Checkpoint metadata not found: {meta_path}")
    meta: dict[str, Any] = torch.load(meta_path, map_location="cpu", weights_only=False)

    if is_fsdp2_module(model):
        import torch.distributed.checkpoint as dcp

        state = _fsdp_state_dicts(model, optimizer)
        dcp.load(state, checkpoint_id=str(ckpt_dir / DCP_DIR))
    else:
        payload = torch.load(ckpt_dir / MODEL_FILE, map_location="cpu", weights_only=True)
        full_state = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
        load_consolidated_state_dict(model, full_state, groups)
        if optimizer is not None:
            optim_path = ckpt_dir / OPTIM_DIR / f"rank_{groups.global_rank:03d}.pt"
            if not optim_path.is_file():
                raise FileNotFoundError(f"Optimizer shard not found for this rank: {optim_path}")
            opt_payload = torch.load(optim_path, map_location="cpu", weights_only=False)
            optimizer.load_state_dict(opt_payload["optimizer"])

    if dist.is_available() and dist.is_initialized():
        dist.barrier()
    return meta


def export_model(
    model: nn.Module,
    groups: ParallelGroups,
    out_dir: str | Path,
    *,
    config: dict[str, Any],
    tokenizer_path: str | Path | None = None,
    step: int | None = None,
) -> Path:
    """Write a self-contained, single-process-loadable model directory."""

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if is_fsdp2_module(model):
        from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict

        full = get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
        state = {k: cast(torch.Tensor, v).detach().cpu().clone() for k, v in full.items()}
    else:
        state = consolidate_state_dict(model, groups)

    if groups.global_rank == 0:
        torch.save({"model": state, "step": step}, out / MODEL_FILE)
        (out / CONFIG_FILE).write_text(json.dumps(config, indent=2), encoding="utf-8")
        if tokenizer_path is not None and Path(tokenizer_path).is_file():
            shutil.copyfile(tokenizer_path, out / TOKENIZER_FILE)
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
    return out


def find_latest_step_dir(ckpt_root: str | Path) -> Path | None:
    """Return the most recent ``step_XXXXXX`` directory, if any."""

    root = Path(ckpt_root)
    if not root.is_dir():
        return None
    latest = root / LATEST_FILE
    if latest.is_file():
        name = latest.read_text(encoding="utf-8").strip()
        candidate = root / name
        if candidate.is_dir():
            return candidate
    step_dirs = sorted(
        (p for p in root.iterdir() if p.is_dir() and p.name.startswith("step_")),
        key=lambda p: int(p.name.split("_")[1]),
    )
    return step_dirs[-1] if step_dirs else None


def prune_checkpoints(ckpt_root: str | Path, keep_last_k: int) -> None:
    """Keep only the newest ``keep_last_k`` ``step_*`` directories."""

    root = Path(ckpt_root)
    if not root.is_dir():
        return
    step_dirs = sorted(
        (p for p in root.iterdir() if p.is_dir() and p.name.startswith("step_")),
        key=lambda p: int(p.name.split("_")[1]),
    )
    for stale in step_dirs[: max(0, len(step_dirs) - keep_last_k)]:
        shutil.rmtree(stale, ignore_errors=True)
