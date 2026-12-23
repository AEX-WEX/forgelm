"""Production-style FastAPI inference server for exported ForgeLM checkpoints.

Endpoints
---------
* ``GET  /healthz``            - liveness / readiness with model metadata
* ``GET  /v1/models``          - model list (OpenAI-compatible shape)
* ``POST /v1/completions``     - JSON completion, or SSE streaming with ``"stream": true``
* ``GET  /metrics``            - Prometheus text exposition (requests, tokens, latency)

Production features: pydantic request validation, prompt-length limits,
thread-safe single-model execution, optional bearer-token auth
(``FORGELM_API_KEY``), request IDs, graceful error mapping, stop sequences and
SSE streaming that matches the OpenAI completions chunk format.
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
import uuid
from collections.abc import Iterator
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field

from forgelm.data.tokenizer import ByteBPETokenizer
from forgelm.inference.generate import generate, load_inference_model, stream_generate
from forgelm.models.transformer import GPTModel
from forgelm.utils import get_logger

log = get_logger("forgelm.serve")


class CompletionRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=100_000)
    max_new_tokens: int = Field(default=128, ge=1, le=2048)
    temperature: float = Field(default=0.8, ge=0.0, le=2.0)
    top_k: int | None = Field(default=None, ge=0, le=10_000)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    seed: int | None = None
    stream: bool = False
    stop: list[str] | None = Field(default=None, max_length=8)


class CompletionChoice(BaseModel):
    text: str
    index: int = 0
    finish_reason: str | None = None


class CompletionUsage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class CompletionResponse(BaseModel):
    id: str
    object: str = "text_completion"
    created: int
    model: str
    choices: list[CompletionChoice]
    usage: CompletionUsage


class InferenceEngine:
    """Thread-safe single-model generation engine."""

    def __init__(self, model_dir: str, *, device: str = "cpu", model_name: str | None = None) -> None:
        import torch

        self.torch = torch
        self.model_dir = model_dir
        self.model: GPTModel
        model, model_cfg, tokenizer = load_inference_model(model_dir, device=device)
        if tokenizer is None:
            raise FileNotFoundError(f"No tokenizer.json found in {model_dir}")
        self.model = model
        self.model_cfg = model_cfg
        self.tokenizer: ByteBPETokenizer = tokenizer
        self.model_name = model_name or f"forgelm-{self.model_cfg.num_parameters() // 1_000_000}M"
        self.device = next(self.model.parameters()).device
        self.lock = threading.Lock()
        self.created = int(time.time())

    @property
    def max_seq_len(self) -> int:
        return self.model_cfg.max_seq_len

    def encode_prompt(self, prompt: str) -> list[int]:
        ids = self.tokenizer.encode(prompt, allow_special=True, add_eos=False)
        if not ids:
            ids = [self.tokenizer.eos_token_id]
        return ids

    def check_length(self, prompt_tokens: list[int], max_new_tokens: int) -> None:
        if len(prompt_tokens) + max_new_tokens > self.max_seq_len:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"prompt ({len(prompt_tokens)} tokens) + max_new_tokens ({max_new_tokens}) "
                    f"exceeds max_seq_len ({self.max_seq_len})"
                ),
            )

    def _generator(self, seed: int | None) -> Any:
        gen = self.torch.Generator(device=self.device)
        if seed is None:
            gen.seed()
        else:
            gen.manual_seed(seed)
        return gen

    def generate_text(
        self,
        request: CompletionRequest,
        prompt_tokens: list[int],
    ) -> tuple[str, str]:
        """Return ``(text, finish_reason)``."""

        self.check_length(prompt_tokens, request.max_new_tokens)
        input_ids = self.torch.tensor([prompt_tokens], dtype=self.torch.long, device=self.device)
        with self.lock:
            output = generate(
                self.model,
                input_ids,
                max_new_tokens=request.max_new_tokens,
                temperature=request.temperature,
                top_k=request.top_k,
                top_p=request.top_p,
                eos_token_id=self.tokenizer.eos_token_id,
                generator=self._generator(request.seed),
            )
        new_ids = output[0, len(prompt_tokens) :].tolist()
        finish_reason = "length"
        if new_ids and new_ids[-1] == self.tokenizer.eos_token_id:
            finish_reason = "stop"
        # EOS has no byte representation, so decoding the new ids drops it naturally.
        text = self.tokenizer.decode(new_ids)
        text, hit_stop = _apply_stop_strings(text, request.stop)
        if hit_stop:
            finish_reason = "stop"
        return text, finish_reason

    def stream_text_events(
        self, request: CompletionRequest, prompt_tokens: list[int]
    ) -> Iterator[tuple[str, str | None]]:
        """Yield ``(delta, finish_reason)`` pairs; ``finish_reason`` is set only on the final event."""

        self.check_length(prompt_tokens, request.max_new_tokens)
        input_ids = self.torch.tensor([prompt_tokens], dtype=self.torch.long, device=self.device)
        generator = self._generator(request.seed)
        emitted = ""
        with self.lock:
            ids: list[int] = []
            for token_id in stream_generate(
                self.model,
                input_ids,
                max_new_tokens=request.max_new_tokens,
                temperature=request.temperature,
                top_k=request.top_k,
                top_p=request.top_p,
                eos_token_id=self.tokenizer.eos_token_id,
                generator=generator,
            ):
                ids.append(token_id)
                full_text = self.tokenizer.decode(ids)
                # Never split inside a multi-byte UTF-8 character that is still incomplete.
                if full_text.endswith("\ufffd"):
                    continue
                if request.stop:
                    truncated, hit_stop = _apply_stop_strings(full_text, request.stop)
                    if hit_stop:
                        if len(truncated) > len(emitted):
                            delta = truncated[len(emitted) :]
                            emitted = truncated
                            yield delta, "stop"
                        else:
                            yield "", "stop"
                        return
                if len(full_text) > len(emitted):
                    delta = full_text[len(emitted) :]
                    emitted = full_text
                    yield delta, None
            # stream_generate stops early on EOS without yielding the EOS id.
            reason = "stop" if len(ids) < request.max_new_tokens else "length"
            yield "", reason

    def stream_text(self, request: CompletionRequest, prompt_tokens: list[int]) -> Iterator[str]:
        """Yield text deltas for a single completion (SSE helper)."""

        for delta, _reason in self.stream_text_events(request, prompt_tokens):
            if delta:
                yield delta


def _apply_stop_strings(text: str, stop: list[str] | None) -> tuple[str, bool]:
    if not stop:
        return text, False
    earliest: int | None = None
    for s in stop:
        if not s:
            continue
        idx = text.find(s)
        if idx != -1 and (earliest is None or idx < earliest):
            earliest = idx
    if earliest is None:
        return text, False
    return text[:earliest], True


class _Metrics:
    def __init__(self) -> None:
        self.requests_total = 0
        self.errors_total = 0
        self.prompt_tokens_total = 0
        self.generated_tokens_total = 0
        self.generation_seconds_total = 0.0

    def render(self) -> str:
        lines = [
            "# HELP forgelm_requests_total Total completion requests",
            "# TYPE forgelm_requests_total counter",
            f"forgelm_requests_total {self.requests_total}",
            "# HELP forgelm_errors_total Total failed completion requests",
            "# TYPE forgelm_errors_total counter",
            f"forgelm_errors_total {self.errors_total}",
            "# HELP forgelm_prompt_tokens_total Prompt tokens processed",
            "# TYPE forgelm_prompt_tokens_total counter",
            f"forgelm_prompt_tokens_total {self.prompt_tokens_total}",
            "# HELP forgelm_generated_tokens_total Tokens generated",
            "# TYPE forgelm_generated_tokens_total counter",
            f"forgelm_generated_tokens_total {self.generated_tokens_total}",
            "# HELP forgelm_generation_seconds_total Time spent generating",
            "# TYPE forgelm_generation_seconds_total counter",
            f"forgelm_generation_seconds_total {self.generation_seconds_total:.6f}",
        ]
        return "\n".join(lines) + "\n"


def create_app(
    model_dir: str,
    *,
    device: str = "cpu",
    api_key: str | None = None,
    model_name: str | None = None,
) -> FastAPI:
    """Build the FastAPI application around a single exported checkpoint."""

    engine = InferenceEngine(model_dir, device=device, model_name=model_name)
    metrics = _Metrics()
    expected_key = api_key if api_key is not None else os.environ.get("FORGELM_API_KEY") or None

    app = FastAPI(title="ForgeLM Inference Server", version="0.1.0")
    app.state.engine = engine
    app.state.metrics = metrics

    def check_auth(authorization: str | None) -> None:
        if expected_key is None:
            return
        if authorization != f"Bearer {expected_key}":
            raise HTTPException(status_code=401, detail="Invalid or missing API key")

    @app.middleware("http")
    async def request_context(request: Request, call_next: Any) -> Any:
        request_id = request.headers.get("x-request-id") or f"cmpl-{uuid.uuid4().hex[:24]}"
        request.state.request_id = request_id
        start = time.perf_counter()
        response = await call_next(request)
        response.headers["x-request-id"] = request_id
        if request.url.path == "/v1/completions":
            log.info(
                "%s %s -> %d in %.1f ms",
                request.method,
                request.url.path,
                response.status_code,
                (time.perf_counter() - start) * 1000,
            )
        return response

    @app.get("/healthz")
    def healthz() -> dict[str, Any]:
        return {
            "status": "ok",
            "model": engine.model_name,
            "device": str(engine.device),
            "max_seq_len": engine.max_seq_len,
            "vocab_size": engine.tokenizer.vocab_size,
        }

    @app.get("/v1/models")
    def list_models(authorization: str | None = Header(default=None)) -> dict[str, Any]:
        check_auth(authorization)
        return {
            "object": "list",
            "data": [
                {"id": engine.model_name, "object": "model", "created": engine.created, "owned_by": "forgelm"}
            ],
        }

    @app.get("/metrics", response_class=PlainTextResponse)
    def get_metrics() -> str:
        return metrics.render()

    @app.post("/v1/completions", response_model=None)
    async def completions(
        request: CompletionRequest,
        http_request: Request,
        authorization: str | None = Header(default=None),
    ) -> CompletionResponse | StreamingResponse:
        check_auth(authorization)
        request_id: str = http_request.state.request_id
        metrics.requests_total += 1
        try:
            prompt_tokens = engine.encode_prompt(request.prompt)
        except Exception as exc:
            metrics.errors_total += 1
            raise HTTPException(status_code=400, detail=f"Failed to encode prompt: {exc}") from exc

        if not request.stream:
            start = time.perf_counter()
            try:
                text, finish_reason = await asyncio.to_thread(engine.generate_text, request, prompt_tokens)
            except HTTPException:
                metrics.errors_total += 1
                raise
            except Exception as exc:  # pragma: no cover - defensive
                metrics.errors_total += 1
                log.exception("generation failed")
                raise HTTPException(status_code=500, detail=f"Generation failed: {exc}") from exc
            elapsed = time.perf_counter() - start
            completion_tokens = len(engine.tokenizer.encode(text, allow_special=False)) if text else 0
            metrics.prompt_tokens_total += len(prompt_tokens)
            metrics.generated_tokens_total += completion_tokens
            metrics.generation_seconds_total += elapsed
            return CompletionResponse(
                id=request_id,
                created=int(time.time()),
                model=engine.model_name,
                choices=[CompletionChoice(text=text, finish_reason=finish_reason)],
                usage=CompletionUsage(
                    prompt_tokens=len(prompt_tokens),
                    completion_tokens=completion_tokens,
                    total_tokens=len(prompt_tokens) + completion_tokens,
                ),
            )

        # Validate before starting the stream so errors are normal HTTP errors.
        try:
            engine.check_length(prompt_tokens, request.max_new_tokens)
        except HTTPException:
            metrics.errors_total += 1
            raise

        def sse() -> Iterator[str]:
            created = int(time.time())
            emitted_tokens = 0
            finish_reason = "length"
            try:
                for delta in engine.stream_text(request, prompt_tokens):
                    emitted_tokens += 1
                    chunk = {
                        "id": request_id,
                        "object": "text_completion.chunk",
                        "created": created,
                        "model": engine.model_name,
                        "choices": [{"text": delta, "index": 0, "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(chunk)}\n\n"
                final = {
                    "id": request_id,
                    "object": "text_completion.chunk",
                    "created": created,
                    "model": engine.model_name,
                    "choices": [{"text": "", "index": 0, "finish_reason": finish_reason}],
                }
                yield f"data: {json.dumps(final)}\n\n"
                yield "data: [DONE]\n\n"
                metrics.prompt_tokens_total += len(prompt_tokens)
                metrics.generated_tokens_total += emitted_tokens
            except Exception as exc:  # pragma: no cover - defensive
                metrics.errors_total += 1
                log.exception("streaming generation failed")
                yield f"data: {json.dumps({'error': str(exc)})}\n\n"
            finally:
                metrics.generation_seconds_total += 0.0

        return StreamingResponse(sse(), media_type="text/event-stream")

    return app


def main(argv: list[str] | None = None) -> None:
    import argparse

    import uvicorn

    parser = argparse.ArgumentParser(description="Run the ForgeLM inference server or Studio UI")
    parser.add_argument("--model", default=None, help="Exported model directory (required unless --studio)")
    parser.add_argument(
        "--studio",
        action="store_true",
        help="Serve ForgeLM Studio: browser UI to configure/train models and prompt them",
    )
    parser.add_argument(
        "--workspace",
        default=".",
        help="Workspace root for --studio (finds runs/, data/, benchmarks/; default: current directory)",
    )
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--device", default=None, help="auto, cpu or cuda (default: auto for Studio, cpu for API)"
    )
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--model-name", default=None)
    args = parser.parse_args(argv)

    if args.studio:
        from forgelm.serve.web import create_studio_app

        app = create_studio_app(
            args.workspace,
            device=args.device or "auto",
            initial_model_id=args.model,
        )
    else:
        if not args.model:
            parser.error("--model is required unless --studio is used")
        app = create_app(
            args.model,
            device=args.device or "cpu",
            api_key=args.api_key,
            model_name=args.model_name,
        )
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
