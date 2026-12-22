from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient

from forgelm.config import ModelConfig
from forgelm.data.tokenizer import ByteBPETokenizer
from forgelm.inference.generate import generate, load_inference_model, sample_next_token
from forgelm.models.transformer import GPTModel
from forgelm.parallel.mappings import ParallelGroups
from forgelm.serve.app import create_app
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


@pytest.fixture
def exported_dir(tmp_path: Path, tiny_tokenizer: tuple[ByteBPETokenizer, Path]) -> Path:
    tokenizer, tok_path = tiny_tokenizer
    torch.manual_seed(0)
    cfg = _tiny_model_config(tokenizer.vocab_size)
    model = GPTModel(cfg)
    out = tmp_path / "exported"
    export_model(
        model,
        ParallelGroups.trivial(),
        out,
        config={"model": cfg.model_dump(mode="json")},
        tokenizer_path=tok_path,
        step=3,
    )
    return out


# --------------------------------------------------------------------------- generation
def test_generate_cached_matches_uncached(tiny_tokenizer: tuple[ByteBPETokenizer, Path]) -> None:
    tokenizer, _ = tiny_tokenizer
    torch.manual_seed(0)
    model = GPTModel(_tiny_model_config(tokenizer.vocab_size)).eval()
    ids = torch.tensor([[65, 66, 67, 68, 69]])
    g1 = torch.Generator().manual_seed(11)
    g2 = torch.Generator().manual_seed(11)
    cached = generate(model, ids, max_new_tokens=10, temperature=0.8, top_k=20, generator=g1, use_cache=True)
    plain = generate(model, ids, max_new_tokens=10, temperature=0.8, top_k=20, generator=g2, use_cache=False)
    assert cached.shape == (1, 15)
    assert torch.equal(cached, plain)


def test_generate_greedy_is_deterministic(tiny_tokenizer: tuple[ByteBPETokenizer, Path]) -> None:
    tokenizer, _ = tiny_tokenizer
    torch.manual_seed(0)
    model = GPTModel(_tiny_model_config(tokenizer.vocab_size)).eval()
    ids = torch.tensor([[65, 66, 67]])
    a = generate(model, ids, max_new_tokens=6, temperature=0.0)
    b = generate(model, ids, max_new_tokens=6, temperature=0.0)
    assert torch.equal(a, b)


def test_generate_respects_eos_and_length_limits(tiny_tokenizer: tuple[ByteBPETokenizer, Path]) -> None:
    tokenizer, _ = tiny_tokenizer
    torch.manual_seed(0)
    model = GPTModel(_tiny_model_config(tokenizer.vocab_size)).eval()
    ids = torch.tensor([[65, 66, 67]])
    eos_only = generate(model, ids, max_new_tokens=5, temperature=0.0, eos_token_id=None)
    assert eos_only.shape == (1, 8)
    with pytest.raises(ValueError, match="max_seq_len"):
        generate(model, ids, max_new_tokens=100, temperature=0.0)
    with pytest.raises(ValueError):
        generate(model, torch.zeros(3, dtype=torch.long), max_new_tokens=1)


def test_sampling_helpers() -> None:
    logits = torch.tensor([[0.1, 5.0, 0.2, 0.3]])
    assert sample_next_token(logits, temperature=0.0).item() == 1
    assert sample_next_token(logits, temperature=1.0, top_k=1).item() == 1
    assert sample_next_token(logits, temperature=1.0, top_p=1e-6).item() == 1
    gen = torch.Generator().manual_seed(0)
    draws = {sample_next_token(logits, temperature=100.0, generator=gen).item() for _ in range(50)}
    assert draws <= {0, 1, 2, 3}
    assert len(draws) > 1


def test_load_exported_model(exported_dir: Path) -> None:
    model, cfg, tokenizer = load_inference_model(exported_dir, device="cpu")
    assert cfg.vocab_size == 280
    assert tokenizer is not None and tokenizer.vocab_size == 280
    out = model(torch.zeros(1, 4, dtype=torch.long))
    assert out.logits is not None and out.logits.shape == (1, 4, 280)


# --------------------------------------------------------------------------- serving
@pytest.fixture
def client(exported_dir: Path) -> TestClient:
    app = create_app(str(exported_dir), device="cpu", model_name="forgelm-test")
    return TestClient(app)


def test_health_and_models(client: TestClient) -> None:
    health = client.get("/healthz")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok" and body["model"] == "forgelm-test" and body["vocab_size"] == 280
    models = client.get("/v1/models")
    assert models.status_code == 200
    assert models.json()["data"][0]["id"] == "forgelm-test"


def test_completion_non_streaming(client: TestClient) -> None:
    response = client.post(
        "/v1/completions",
        json={"prompt": "once upon a time", "max_new_tokens": 5, "temperature": 0.0},
    )
    assert response.status_code == 200
    assert "x-request-id" in response.headers
    body = response.json()
    assert body["object"] == "text_completion"
    assert body["model"] == "forgelm-test"
    assert body["choices"][0]["finish_reason"] in {"length", "stop"}
    usage = body["usage"]
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]
    assert usage["prompt_tokens"] > 0

    metrics = client.get("/metrics")
    assert metrics.status_code == 200
    assert "forgelm_requests_total 1" in metrics.text
    assert "forgelm_generated_tokens_total" in metrics.text


def test_completion_streaming_sse(client: TestClient) -> None:
    response = client.post(
        "/v1/completions",
        json={"prompt": "the sun was", "max_new_tokens": 4, "temperature": 0.0, "stream": True},
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = [line[len("data: ") :] for line in response.text.splitlines() if line.startswith("data: ")]
    assert events[-1] == "[DONE]"
    chunks = [json.loads(event) for event in events[:-1]]
    assert all(chunk["object"] == "text_completion.chunk" for chunk in chunks)
    assert all(chunk["choices"][0]["finish_reason"] is None for chunk in chunks[:-1])
    assert chunks[-1]["choices"][0]["finish_reason"] in {"length", "stop"}
    assert "".join(chunk["choices"][0]["text"] for chunk in chunks) != ""


def test_completion_validation_errors(client: TestClient) -> None:
    too_long = client.post("/v1/completions", json={"prompt": "hello", "max_new_tokens": 100})
    assert too_long.status_code == 400
    assert "exceeds max_seq_len" in too_long.json()["detail"]
    invalid = client.post("/v1/completions", json={"prompt": "hello", "max_new_tokens": 0})
    assert invalid.status_code == 422
    missing = client.post("/v1/completions", json={})
    assert missing.status_code == 422


def test_completion_stop_strings(client: TestClient) -> None:
    response = client.post(
        "/v1/completions",
        json={"prompt": "once upon a time", "max_new_tokens": 8, "temperature": 0.0, "stop": ["e"]},
    )
    assert response.status_code == 200
    body = response.json()
    assert "e" not in body["choices"][0]["text"]
    assert body["choices"][0]["finish_reason"] in {"stop", "length"}


def test_api_key_auth(exported_dir: Path) -> None:
    app = create_app(str(exported_dir), device="cpu", api_key="s3cret")
    authed = TestClient(app)
    payload = {"prompt": "hello", "max_new_tokens": 2, "temperature": 0.0}
    assert authed.post("/v1/completions", json=payload).status_code == 401
    assert authed.get("/v1/models").status_code == 401
    ok = authed.post("/v1/completions", json=payload, headers={"Authorization": "Bearer s3cret"})
    assert ok.status_code == 200
    assert authed.get("/v1/models", headers={"Authorization": "Bearer s3cret"}).status_code == 200
    assert authed.get("/healthz").status_code == 200
