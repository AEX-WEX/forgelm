"""Multi-process correctness tests on CPU/gloo.

These verify that the parallel implementations compute the *same* mathematics
as a single-process reference:

* ``TP=2`` vs ``TP=1``: identical logits, loss and gradients (all-reduced
  across TP shards) after loading the same consolidated weights.
* ``PP=2`` (GPipe and 1F1B) vs ``PP=1``: identical mean loss and per-parameter
  gradients over 4 micro-batches.
* ``DDP`` vs ``FSDP2`` (2 data-parallel ranks): identical loss trajectory,
  evaluation loss and final weights through the full ``Trainer``.

Every test launches real OS processes with ``torch.multiprocessing.spawn`` and
the gloo backend, so no GPU is required.
"""

from __future__ import annotations

import json
import os
import socket
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from conftest import assert_state_close, make_model_config, make_train_config
from forgelm.config import ModelConfig, ParallelConfig
from forgelm.models.transformer import GPTModel, build_model
from forgelm.parallel.distributed import DistributedContext
from forgelm.parallel.mappings import build_parallel_groups
from forgelm.parallel.pipeline import build_pipeline_schedule
from forgelm.training.checkpoint import load_consolidated_state_dict
from forgelm.training.trainer import Trainer

pytestmark = pytest.mark.distributed


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _set_env(rank: int, world_size: int, port: int) -> None:
    os.environ.update(
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        RANK=str(rank),
        WORLD_SIZE=str(world_size),
    )


# --------------------------------------------------------------------------- TP worker
def _tp_worker(rank: int, world_size: int, port: int, payload_path: str) -> None:
    _set_env(rank, world_size, port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        payload = torch.load(payload_path, map_location="cpu", weights_only=False)
        cfg = ModelConfig.model_validate(payload["model_config"])
        groups = build_parallel_groups(world_size, rank, tp_size=2, pp_size=1, backend="gloo")
        model = build_model(cfg, groups)
        load_consolidated_state_dict(model, payload["state"], groups)
        x, y = payload["x"], payload["y"]
        out = model(x, labels=y, return_logits=False)
        assert out.loss is not None
        out.loss.backward()
        grads: dict[str, torch.Tensor] = {}
        tp_group = groups.tp_group
        assert tp_group is not None
        for name, param in model.named_parameters():
            assert param.grad is not None
            grad = param.grad.detach().clone()
            ref_shape = tuple(payload["grad_shapes"][name])
            if tuple(grad.shape) == ref_shape:
                # Replicated parameter (e.g. LayerNorm): every rank holds the
                # full gradient; no reduction needed.
                full = grad
            else:
                # Sharded parameter (vocab-parallel embedding, column-parallel
                # weight sharded on dim 0, row-parallel weight sharded on dim 1).
                shard_dim = 0 if grad.shape[0] != ref_shape[0] else 1
                gathered = [torch.empty_like(grad) for _ in range(world_size)]
                dist.all_gather(gathered, grad, group=tp_group)
                full = torch.cat(gathered, dim=shard_dim)
            assert tuple(full.shape) == ref_shape, f"{name}: {tuple(full.shape)} vs {ref_shape}"
            grads[name] = full
        with torch.no_grad():
            logits = model(x).logits
        if rank == 0:
            torch.save(
                {"loss": float(out.loss.item()), "grads": grads, "logits": logits},
                payload_path.replace(".pt", "_out.pt"),
            )
    finally:
        dist.destroy_process_group()


def test_tensor_parallel_matches_single_process(tmp_path: Path) -> None:
    cfg = make_model_config(
        vocab_size=64,
        d_model=32,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=64,
        max_seq_len=16,
        tie_embeddings=True,
    )
    torch.manual_seed(3)
    reference = GPTModel(cfg)
    x = torch.randint(0, 64, (2, 16))
    y = torch.randint(0, 64, (2, 16))
    with torch.no_grad():
        ref_logits = reference(x).logits
    ref_out = reference(x, labels=y, return_logits=False)
    assert ref_out.loss is not None
    ref_out.loss.backward()
    ref_grads = {
        name: p.grad.detach().clone() for name, p in reference.named_parameters() if p.grad is not None
    }

    payload_path = tmp_path / "tp_payload.pt"
    torch.save(
        {
            "model_config": cfg.model_dump(mode="json"),
            "state": {k: v.detach().clone() for k, v in reference.state_dict().items()},
            "x": x,
            "y": y,
            "loss": float(ref_out.loss.item()),
            "grad_shapes": {name: list(grad.shape) for name, grad in ref_grads.items()},
        },
        payload_path,
    )
    mp.spawn(_tp_worker, args=(2, _free_port(), str(payload_path)), nprocs=2, join=True)
    result = torch.load(tmp_path / "tp_payload_out.pt", map_location="cpu", weights_only=False)

    assert result["loss"] == pytest.approx(float(ref_out.loss.item()), abs=1e-5)
    assert ref_logits is not None
    torch.testing.assert_close(result["logits"], ref_logits, atol=1e-5, rtol=1e-4)
    assert set(result["grads"]) == set(ref_grads)
    for name, grad in ref_grads.items():
        torch.testing.assert_close(
            result["grads"][name], grad, atol=2e-5, rtol=1e-4, msg=lambda m, n=name: f"{n}: {m}"
        )


# --------------------------------------------------------------------------- PP worker
def _pp_worker(rank: int, world_size: int, port: int, payload_path: str) -> None:
    _set_env(rank, world_size, port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        payload = torch.load(payload_path, map_location="cpu", weights_only=False)
        cfg = ModelConfig.model_validate(payload["model_config"])
        groups = build_parallel_groups(world_size, rank, tp_size=1, pp_size=2, backend="gloo")
        model = build_model(cfg, groups)
        load_consolidated_state_dict(model, payload["state"], groups)
        x_batches, y_batches = payload["x"], payload["y"]
        num_microbatches = x_batches.shape[0]
        results = {}
        for schedule_name in ("1f1b", "gpipe"):
            model.zero_grad(set_to_none=True)
            schedule = build_pipeline_schedule(
                model,
                groups,
                num_microbatches=num_microbatches,
                activation_shape=(x_batches.shape[1], x_batches.shape[2], cfg.d_model),
                comm_dtype=torch.float32,
                device=torch.device("cpu"),
                schedule=schedule_name,
            )
            micro_batches = [
                (
                    x_batches[i] if model.is_first_stage else None,
                    y_batches[i] if model.is_last_stage else None,
                )
                for i in range(num_microbatches)
            ]
            loss = schedule.run_step(micro_batches)
            grads = {
                name: param.grad.detach().clone()
                for name, param in model.named_parameters()
                if param.grad is not None
            }
            results[schedule_name] = {"loss": loss, "grads": grads}
        torch.save(results, payload_path.replace(".pt", f"_rank{rank}.pt"))
    finally:
        dist.destroy_process_group()


def test_pipeline_parallel_matches_single_process(tmp_path: Path) -> None:
    cfg = make_model_config(
        vocab_size=64,
        d_model=32,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=64,
        max_seq_len=16,
        tie_embeddings=False,
    )
    torch.manual_seed(5)
    reference = GPTModel(cfg)
    num_microbatches, micro_bs, seq_len = 4, 2, 12
    x_batches = torch.randint(0, 64, (num_microbatches, micro_bs, seq_len))
    y_batches = torch.randint(0, 64, (num_microbatches, micro_bs, seq_len))
    ref_loss = 0.0
    for i in range(num_microbatches):
        out = reference(x_batches[i], labels=y_batches[i], return_logits=False)
        assert out.loss is not None
        (out.loss / num_microbatches).backward()
        ref_loss += float(out.loss.item()) / num_microbatches
    ref_grads = {
        name: p.grad.detach().clone() for name, p in reference.named_parameters() if p.grad is not None
    }

    payload_path = tmp_path / "pp_payload.pt"
    torch.save(
        {
            "model_config": cfg.model_dump(mode="json"),
            "state": {k: v.detach().clone() for k, v in reference.state_dict().items()},
            "x": x_batches,
            "y": y_batches,
        },
        payload_path,
    )
    mp.spawn(_pp_worker, args=(2, _free_port(), str(payload_path)), nprocs=2, join=True)

    merged_grads: dict[str, dict[str, torch.Tensor]] = {"1f1b": {}, "gpipe": {}}
    losses: dict[str, list[float]] = {"1f1b": [], "gpipe": []}
    for rank in range(2):
        part = torch.load(tmp_path / f"pp_payload_rank{rank}.pt", map_location="cpu", weights_only=False)
        for schedule_name, result in part.items():
            merged_grads[schedule_name].update(result["grads"])
            losses[schedule_name].append(result["loss"])

    for schedule_name in ("1f1b", "gpipe"):
        # Both pipeline stages receive the broadcast loss.
        assert losses[schedule_name] == pytest.approx([ref_loss, ref_loss], abs=1e-5)
        assert set(merged_grads[schedule_name]) == set(ref_grads)
        for name, grad in ref_grads.items():
            torch.testing.assert_close(
                merged_grads[schedule_name][name],
                grad,
                atol=2e-5,
                rtol=1e-4,
                msg=lambda m, n=name, s=schedule_name: f"{s} {n}: {m}",
            )


# --------------------------------------------------------------------------- DP worker
def _dp_worker(rank: int, world_size: int, port: int, backend_name: str, out_dir: str, data_dir: str) -> None:
    _set_env(rank, world_size, port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        cfg = make_train_config(
            train_bin=str(Path(data_dir) / "train.bin"),
            val_bin=str(Path(data_dir) / "val.bin"),
            output_dir=out_dir,
            max_steps=3,
            global_batch_size=8,
            micro_batch_size=2,
            seq_len=16,
            eval_interval=3,
            eval_iters=1,
            save_interval=3,
            log_interval=1,
            resume=False,
        )
        cfg = cfg.model_copy(update={"parallel": ParallelConfig(data_parallel_backend=backend_name)})
        groups = build_parallel_groups(world_size, rank, tp_size=1, pp_size=1, backend="gloo")
        ctx = DistributedContext(
            rank=rank,
            world_size=world_size,
            local_rank=rank,
            device=torch.device("cpu"),
            backend="gloo",
            initialized=True,
        )
        Trainer(cfg, ctx=ctx, groups=groups).train()
    finally:
        dist.destroy_process_group()


def test_ddp_and_fsdp2_match_end_to_end(tmp_path: Path, tiny_bins: dict[str, object]) -> None:
    import shutil

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    shutil.copyfile(str(tiny_bins["train_bin"]), data_dir / "train.bin")
    shutil.copyfile(str(tiny_bins["val_bin"]), data_dir / "val.bin")

    out_dirs = {"ddp": tmp_path / "ddp", "fsdp2": tmp_path / "fsdp2"}
    for backend_name, out_dir in out_dirs.items():
        mp.spawn(
            _dp_worker,
            args=(2, _free_port(), backend_name, str(out_dir), str(data_dir)),
            nprocs=2,
            join=True,
        )

    def read_metrics(out_dir: Path) -> dict[int, dict[str, float]]:
        rows = [json.loads(line) for line in (out_dir / "metrics.jsonl").read_text().splitlines()]
        merged: dict[int, dict[str, float]] = {}
        for row in rows:
            merged.setdefault(int(row["step"]), {}).update(
                {k: float(v) for k, v in row.items() if isinstance(v, (int, float))}
            )
        return merged

    ddp_metrics = read_metrics(out_dirs["ddp"])
    fsdp_metrics = read_metrics(out_dirs["fsdp2"])
    assert set(ddp_metrics) == set(fsdp_metrics) == {1, 2, 3}
    for step in (1, 2, 3):
        assert ddp_metrics[step]["train/loss"] == pytest.approx(fsdp_metrics[step]["train/loss"], abs=1e-5)
        assert ddp_metrics[step]["train/grad_norm"] == pytest.approx(
            fsdp_metrics[step]["train/grad_norm"], abs=1e-4
        )
    # Evaluation ran at step 3 (eval_interval=3) and must agree across backends.
    assert ddp_metrics[3]["eval/loss"] == pytest.approx(fsdp_metrics[3]["eval/loss"], abs=1e-5)

    ddp_state = torch.load(out_dirs["ddp"] / "model" / "model.pt", map_location="cpu", weights_only=True)[
        "model"
    ]
    fsdp_state = torch.load(out_dirs["fsdp2"] / "model" / "model.pt", map_location="cpu", weights_only=True)[
        "model"
    ]
    assert_state_close(ddp_state, fsdp_state, atol=2e-5)

    # Both resumable checkpoint formats are present.
    assert (out_dirs["ddp"] / "checkpoints" / "step_000003" / "optim" / "rank_000.pt").is_file()
    assert (out_dirs["ddp"] / "checkpoints" / "step_000003" / "optim" / "rank_001.pt").is_file()
    assert (out_dirs["fsdp2"] / "checkpoints" / "step_000003" / "dcp").is_dir()
    assert (out_dirs["fsdp2"] / "checkpoints" / "step_000003" / "model.pt").is_file()
