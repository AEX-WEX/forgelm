"""Tests for the ForgeLM Studio web UI backend and static assets."""

from __future__ import annotations

import json
import shutil
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from forgelm.config import ModelConfig
from forgelm.data.tokenizer import ByteBPETokenizer
from forgelm.models.transformer import GPTModel
from forgelm.parallel.mappings import ParallelGroups
from forgelm.serve.studio import StudioService
from forgelm.serve.web import create_studio_app
from forgelm.training.checkpoint import export_model


def _tiny_model_config(vocab_size: int) -> ModelConfig:
    return ModelConfig(
        vocab_size=vocab_size,
        d_model=32,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=64,
        max_seq_len=48,
        dropout=0.0,
        tie_embeddings=True,
    )


def _valid_payload(tokenizer: ByteBPETokenizer) -> dict[str, Any]:
    return {
        "name": "unit",
        "dataset_id": "data/toy",
        "device": "cpu",
        "model": {
            "vocab_size": tokenizer.vocab_size,
            "d_model": 32,
            "n_layers": 2,
            "n_heads": 4,
            "n_kv_heads": 2,
            "d_ff": 64,
            "max_seq_len": 32,
            "dropout": 0.0,
            "tie_embeddings": True,
        },
        "train": {
            "seed": 7,
            "max_steps": 2,
            "global_batch_size": 4,
            "micro_batch_size": 2,
            "seq_len": 16,
            "lr": 0.001,
            "min_lr": 0.0001,
            "warmup_steps": 1,
            "weight_decay": 0.01,
            "grad_clip": 1.0,
            "precision": "fp32",
            "eval_interval": 1,
            "eval_iters": 1,
            "log_interval": 1,
            "save_interval": 2,
        },
    }


@pytest.fixture
def workspace(tmp_path: Path, tiny_tokenizer: tuple[ByteBPETokenizer, Path]) -> tuple[Path, ByteBPETokenizer]:
    tokenizer, tok_path = tiny_tokenizer
    root = tmp_path / "ws"
    model_dir = root / "runs" / "tiny" / "model"
    model_dir.mkdir(parents=True)
    torch.manual_seed(0)
    cfg = _tiny_model_config(tokenizer.vocab_size)
    export_model(
        GPTModel(cfg),
        ParallelGroups.trivial(),
        model_dir,
        config={"model": cfg.model_dump(mode="json")},
        tokenizer_path=tok_path,
        step=3,
    )
    (root / "runs" / "tiny" / "summary.json").write_text(
        json.dumps(
            {
                "final_step": 3,
                "best_val_loss": 1.25,
                "tokens_seen": 4096,
                "wall_time_seconds": 1.5,
            }
        ),
        encoding="utf-8",
    )

    ds_dir = root / "data" / "toy"
    ds_dir.mkdir(parents=True)
    shutil.copyfile(tok_path, ds_dir / "tokenizer.json")
    rng = np.random.default_rng(0)
    rng.integers(0, tokenizer.vocab_size, size=2048, dtype=np.uint16).tofile(ds_dir / "train.bin")
    rng.integers(0, tokenizer.vocab_size, size=512, dtype=np.uint16).tofile(ds_dir / "val.bin")
    meta = {
        "dataset": "toy",
        "vocab_size": tokenizer.vocab_size,
        "eos_token_id": tokenizer.eos_token_id,
        "dtype": "uint16",
        "num_train_tokens": 2048,
        "num_val_tokens": 512,
    }
    (ds_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return root, tokenizer


@pytest.fixture
def studio(workspace: tuple[Path, ByteBPETokenizer]) -> Iterator[tuple[TestClient, Path, ByteBPETokenizer]]:
    root, tokenizer = workspace
    app = create_studio_app(str(root), device="cpu", initial_model_id="runs/tiny/model")
    with TestClient(app) as client:
        yield client, root, tokenizer


def test_ui_assets_and_state(studio: tuple[TestClient, Path, ByteBPETokenizer]) -> None:
    client, root, _ = studio
    index = client.get("/")
    assert index.status_code == 200
    assert "ForgeLM Studio" in index.text
    assert "/static/app.js" in index.text and "/static/styles.css" in index.text
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/styles.css").status_code == 200

    state = client.get("/api/studio/state").json()
    assert state["device"] == "cpu"
    assert state["active_model_id"] == "runs/tiny/model"
    assert state["root"] == str(root.resolve())
    assert [m["id"] for m in state["models"]] == ["runs/tiny/model"]
    assert state["models"][0]["summary"]["best_val_loss"] == 1.25
    assert [d["id"] for d in state["datasets"]] == ["data/toy"]
    active = state["active_model"]
    assert active["max_seq_len"] == 48
    assert active["vocab_size"] == 280
    assert active["params"] == _tiny_model_config(280).num_parameters()

    tok = client.post("/api/studio/tokenize", json={"prompt": "once upon a time"}).json()
    assert tok["tokens"] > 0 and tok["max_seq_len"] == 48
    assert client.post("/api/studio/tokenize", json={"prompt": ""}).json()["tokens"] == 0


def test_generate_json_and_stream_match(studio: tuple[TestClient, Path, ByteBPETokenizer]) -> None:
    client, _, _ = studio
    payload = {
        "prompt": "once upon a time",
        "max_new_tokens": 5,
        "temperature": 0.0,
        "seed": 0,
        "stream": False,
    }
    response = client.post("/api/studio/generate", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["model_id"] == "runs/tiny/model"
    assert body["prompt_tokens"] > 0
    assert body["finish_reason"] in {"length", "stop"}
    assert body["completion_tokens"] >= 0
    assert body["elapsed_ms"] >= 0

    stream_payload = {**payload, "stream": True}
    streamed = client.post("/api/studio/generate", json=stream_payload)
    assert streamed.status_code == 200
    assert streamed.headers["content-type"].startswith("text/event-stream")
    events = [line[len("data: ") :] for line in streamed.text.splitlines() if line.startswith("data: ")]
    assert events[-1] == "[DONE]"
    decoded = [json.loads(event) for event in events[:-1]]
    deltas = "".join(evt["text"] for evt in decoded if evt["type"] == "delta")
    done = [evt for evt in decoded if evt["type"] == "done"]
    assert len(done) == 1
    assert done[0]["text"] == deltas == body["text"]
    assert done[0]["finish_reason"] == body["finish_reason"]
    assert done[0]["prompt_tokens"] == body["prompt_tokens"]

    # Stop sequences truncate the generated continuation and report finish_reason="stop".
    if body["text"]:
        stopped = client.post(
            "/api/studio/generate",
            json={**payload, "seed": 0, "stop": [body["text"]]},
        )
        assert stopped.status_code == 200
        stopped_body = stopped.json()
        assert stopped_body["finish_reason"] == "stop"
        assert stopped_body["text"] == ""


def test_generate_validation_and_missing_model(studio: tuple[TestClient, Path, ByteBPETokenizer]) -> None:
    client, _, _ = studio
    too_long = client.post("/api/studio/generate", json={"prompt": "hello", "max_new_tokens": 200})
    assert too_long.status_code == 400
    assert "exceeds max_seq_len" in too_long.json()["detail"]
    missing = client.post("/api/studio/generate", json={})
    assert missing.status_code == 422
    bad_temp = client.post(
        "/api/studio/generate",
        json={"prompt": "hello", "max_new_tokens": 2, "temperature": 5.0},
    )
    assert bad_temp.status_code == 422


def test_model_switching_and_errors(workspace: tuple[Path, ByteBPETokenizer]) -> None:
    root, _ = workspace
    shutil.copytree(root / "runs" / "tiny" / "model", root / "runs" / "other" / "model")
    app = create_studio_app(str(root), device="cpu", auto_load=False)
    with TestClient(app) as client:
        state = client.get("/api/studio/state").json()
        assert state["active_model_id"] is None
        no_model = client.post("/api/studio/generate", json={"prompt": "hi", "max_new_tokens": 2})
        assert no_model.status_code == 409
        assert client.post("/api/studio/tokenize", json={"prompt": "hi"}).json()["tokens"] is None

        loaded = client.post("/api/studio/models/load", json={"model_id": "runs/tiny/model"})
        assert loaded.status_code == 200
        assert loaded.json()["active_model"]["label"] == "tiny"
        assert client.get("/api/studio/state").json()["active_model_id"] == "runs/tiny/model"

        switched = client.post(
            "/api/studio/generate",
            json={"prompt": "once upon a time", "max_new_tokens": 2, "model_id": "runs/other/model"},
        )
        assert switched.status_code == 200
        assert switched.json()["model_id"] == "runs/other/model"

        missing = client.post("/api/studio/models/load", json={"model_id": "runs/nope/model"})
        assert missing.status_code == 404
        assert client.post("/api/studio/models/load", json={}).status_code == 422


def test_validate_config(studio: tuple[TestClient, Path, ByteBPETokenizer]) -> None:
    client, _, tokenizer = studio
    payload = _valid_payload(tokenizer)
    valid = client.post("/api/studio/validate", json=payload).json()
    assert valid["valid"] is True and valid["errors"] == []
    expected_params = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        d_model=32,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=64,
        max_seq_len=32,
    ).num_parameters()
    assert valid["params"] == expected_params
    assert valid["head_dim"] == 8
    assert valid["tokens_per_step"] == 64
    assert valid["total_tokens"] == 128
    assert valid["grad_accum"] == 2
    assert "model:" in valid["yaml"]

    bad_heads = _valid_payload(tokenizer)
    bad_heads["model"]["n_heads"] = 3
    res = client.post("/api/studio/validate", json=bad_heads).json()
    assert res["valid"] is False and any("divisible" in e["msg"] for e in res["errors"])

    bad_vocab = _valid_payload(tokenizer)
    bad_vocab["model"]["vocab_size"] = 100
    res = client.post("/api/studio/validate", json=bad_vocab).json()
    assert res["valid"] is False
    assert any(e["loc"] == "model.vocab_size" for e in res["errors"])

    bad_seq = _valid_payload(tokenizer)
    bad_seq["train"]["seq_len"] = 64
    res = client.post("/api/studio/validate", json=bad_seq).json()
    assert res["valid"] is False and any("seq_len" in e["msg"] for e in res["errors"])

    bad_dataset = _valid_payload(tokenizer)
    bad_dataset["dataset_id"] = "data/missing"
    res = client.post("/api/studio/validate", json=bad_dataset).json()
    assert res["valid"] is False
    assert any(e["loc"] == "dataset_id" for e in res["errors"])

    bad_batch = _valid_payload(tokenizer)
    bad_batch["train"]["global_batch_size"] = 5
    res = client.post("/api/studio/validate", json=bad_batch).json()
    assert res["valid"] is False and any("divisible" in e["msg"] for e in res["errors"])

    with_parallel = _valid_payload(tokenizer)
    with_parallel["parallel"] = {"tensor_parallel_size": 2}
    res = client.post("/api/studio/validate", json=with_parallel).json()
    assert res["valid"] is False and any(e["loc"] == "parallel" for e in res["errors"])


def test_train_tiny_job_end_to_end(workspace: tuple[Path, ByteBPETokenizer]) -> None:
    root, tokenizer = workspace
    app = create_studio_app(str(root), device="cpu", auto_load=False)
    payload = _valid_payload(tokenizer)
    payload["model"]["n_layers"] = 1
    payload["model"]["max_seq_len"] = 16
    payload["name"] = "e2e"

    with TestClient(app) as client:
        invalid = _valid_payload(tokenizer)
        invalid["model"]["vocab_size"] = 3
        rejected = client.post("/api/studio/train", json=invalid)
        assert rejected.status_code == 422
        assert any(e["loc"] == "model.vocab_size" for e in rejected.json()["detail"]["errors"])

        started = client.post("/api/studio/train", json=payload)
        assert started.status_code == 200
        job = started.json()["job"]
        job_id = job["id"]
        assert job["status"] == "running" and job["output_dir"].startswith("runs/studio/")

        deadline = time.time() + 120
        final: dict[str, Any] | None = None
        while time.time() < deadline:
            status = client.get("/api/studio/train/status", params={"job_id": job_id}).json()["job"]
            if status["status"] != "running":
                final = status
                break
            time.sleep(0.25)
        assert final is not None, "training job did not finish in time"
        assert final["status"] == "completed", final.get("error") or final.get("log_tail")
        assert final["returncode"] == 0
        assert final["model_id"] == f"runs/studio/{job_id}/model"
        assert final["summary"]["final_step"] == 2
        assert final["summary"]["best_val_loss"] is not None
        assert final["latest_metric"] is not None
        assert "step" in final["latest_metric"]
        assert len(final["metrics_tail"]) >= 2
        assert all(isinstance(row.get("step"), int) for row in final["metrics_tail"])
        assert any("train/loss" in row for row in final["metrics_tail"])
        assert (root / final["model_id"] / "model.pt").is_file()

        state = client.get("/api/studio/state").json()
        assert final["model_id"] in [m["id"] for m in state["models"]]

        loaded = client.post("/api/studio/models/load", json={"model_id": final["model_id"]})
        assert loaded.status_code == 200
        assert loaded.json()["active_model"]["max_seq_len"] == 16
        answer = client.post(
            "/api/studio/generate",
            json={
                "prompt": "once upon a time",
                "max_new_tokens": 3,
                "temperature": 0.0,
                "stream": True,
            },
        )
        assert answer.status_code == 200
        assert "data: [DONE]" in answer.text
        assert '"type": "done"' in answer.text


def test_stop_running_job(workspace: tuple[Path, ByteBPETokenizer]) -> None:
    root, tokenizer = workspace
    app = create_studio_app(str(root), device="cpu", auto_load=False)
    payload = _valid_payload(tokenizer)
    payload["name"] = "stoppable"
    payload["model"]["n_layers"] = 1
    payload["model"]["max_seq_len"] = 16
    payload["train"]["max_steps"] = 5000
    payload["train"]["save_interval"] = 5000

    with TestClient(app) as client:
        started = client.post("/api/studio/train", json=payload)
        assert started.status_code == 200
        job_id = started.json()["job"]["id"]
        try:
            conflict = client.post("/api/studio/train", json=payload)
            assert conflict.status_code == 409

            stopped = client.post("/api/studio/train/stop")
            assert stopped.status_code == 200
            deadline = time.time() + 20
            status = None
            while time.time() < deadline:
                status = client.get("/api/studio/train/status", params={"job_id": job_id}).json()["job"]
                if status["status"] != "running":
                    break
                time.sleep(0.2)
            assert status is not None and status["status"] == "stopped"
            assert status["model_id"] is None
        finally:
            app.state.service.jobs.shutdown()


def test_benchmarks_endpoint_reads_committed_results() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    service = StudioService(repo_root)
    evidence = service.evidence()
    assert [row["case"] for row in evidence["comparison"]] == ["single", "ddp2", "tp2", "pp2"]
    single = evidence["comparison"][0]
    assert single["forgelm_ms"] == pytest.approx(63.58)
    assert single["mc_ms"] == pytest.approx(92.56)
    assert single["mc_vs_forgelm"] == pytest.approx(92.56 / 63.58, rel=1e-3)
    assert single["forgelm_scaling"] == pytest.approx(1.0)
    assert evidence["caveats"] and evidence["pending"]

    app = create_studio_app(str(repo_root), device="cpu", auto_load=False)
    with TestClient(app) as client:
        response = client.get("/api/studio/benchmarks")
        assert response.status_code == 200
        body = response.json()
        assert len(body["comparison"]) == 4
        assert body["environment"]["gpus"][0]["name"] == "Tesla T4"
