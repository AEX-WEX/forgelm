"""ForgeLM Studio: local-first browser UI over the training and serving stack.

The Studio exposes the existing validated machinery through a small JSON API
and serves a dependency-free single-page app:

* discover exported checkpoints and prepared datasets in the workspace;
* load a checkpoint on demand and generate answers (SSE streaming or JSON);
* validate architecture + training parameters with the same pydantic ``Config``
  used by the CLI, then run a single-process training job in the background;
* surface the committed benchmark evidence for the Benchmarks tab.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from forgelm.serve.app import CompletionRequest, InferenceEngine
from forgelm.serve.studio import StudioService, StudioValidationError
from forgelm.utils import get_logger

log = get_logger("forgelm.studio")

STATIC_DIR = Path(__file__).resolve().parent / "static"


class StudioGenerateRequest(CompletionRequest):
    model_id: str | None = None


class ModelRuntime:
    """Hold at most one loaded :class:`InferenceEngine` and swap checkpoints safely."""

    def __init__(self, service: StudioService, *, device: str = "auto") -> None:
        self.service = service
        self.requested_device = device
        self.device = self._resolve_device(device)
        self._lock = threading.Lock()
        self._load_lock = threading.Lock()
        self._engine: InferenceEngine | None = None
        self._model_id: str | None = None
        self._last_error: str | None = None

    @staticmethod
    def _resolve_device(device: str) -> str:
        import torch

        if device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False")
        if device not in {"cpu", "cuda"}:
            raise ValueError("device must be auto, cpu or cuda")
        return device

    @property
    def model_id(self) -> str | None:
        with self._lock:
            return self._model_id

    def engine(self) -> InferenceEngine:
        with self._lock:
            engine = self._engine
        if engine is None:
            raise HTTPException(
                status_code=409,
                detail="No model is loaded. Pick a checkpoint in Playground or train one first.",
            )
        return engine

    def describe(self) -> dict[str, Any] | None:
        with self._lock:
            engine = self._engine
            model_id = self._model_id
        if engine is None or model_id is None:
            return None
        cfg = engine.model_cfg
        info: dict[str, Any] = {
            "id": model_id,
            "name": engine.model_name,
            "device": str(engine.device),
            "params": cfg.num_parameters(),
            "vocab_size": engine.tokenizer.vocab_size,
            "max_seq_len": cfg.max_seq_len,
            "config": cfg.model_dump(mode="json"),
        }
        entry = self.service.find_model(model_id)
        if entry is not None:
            info["label"] = entry["label"]
            info["size_mb"] = entry["size_mb"]
            info["summary"] = entry["summary"]
        return info

    def load(self, model_id: str) -> dict[str, Any]:
        entry = self.service.find_model(model_id)
        if entry is None:
            raise HTTPException(status_code=404, detail=f"Model '{model_id}' was not found")
        model_dir = self.service.root / entry["path"]
        with self._load_lock:
            with self._lock:
                already_loaded = self._model_id == entry["id"] and self._engine is not None
            if already_loaded:
                return self.describe() or {}
            try:
                engine = InferenceEngine(
                    str(model_dir),
                    device=self.device,
                    model_name=str(entry["label"]),
                )
            except Exception as exc:
                self._last_error = str(exc)
                raise HTTPException(status_code=500, detail=f"Failed to load model: {exc}") from exc
            import torch

            with self._lock:
                self._engine = engine
                self._model_id = entry["id"]
                self._last_error = None
            if self.device == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()
        return self.describe() or {}


def _sse_event(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def create_studio_app(
    root: str | Path = ".",
    *,
    device: str = "auto",
    initial_model_id: str | None = None,
    auto_load: bool = True,
) -> FastAPI:
    """Build the FastAPI application serving the Studio UI and its JSON API."""

    root_path = Path(root).resolve()
    service = StudioService(root_path)
    runtime = ModelRuntime(service, device=device)

    if initial_model_id:
        runtime.load(initial_model_id)
    elif auto_load:
        models = service.models()
        if models:
            try:
                runtime.load(str(models[0]["id"]))
            except HTTPException as exc:
                log.warning("Studio auto-load failed: %s", exc.detail)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        yield
        service.jobs.shutdown()

    app = FastAPI(title="ForgeLM Studio", version="0.1.0", lifespan=lifespan)
    app.state.service = service
    app.state.runtime = runtime

    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-store"})

    @app.get("/api/studio/state")
    def get_state() -> dict[str, Any]:
        import torch

        cuda_available = bool(torch.cuda.is_available())
        gpu_name = torch.cuda.get_device_name(0) if cuda_available else None
        return {
            "device": runtime.device,
            "requested_device": runtime.requested_device,
            "cuda_available": cuda_available,
            "gpu_name": gpu_name,
            "torch": torch.__version__,
            "root": str(root_path),
            "models": service.models(),
            "datasets": service.datasets(),
            "active_model_id": runtime.model_id,
            "active_model": runtime.describe(),
            "job": service.jobs.status(),
        }

    @app.post("/api/studio/models/load")
    async def load_model(payload: dict[str, Any]) -> dict[str, Any]:
        model_id = payload.get("model_id")
        if not isinstance(model_id, str) or not model_id:
            raise HTTPException(status_code=422, detail="model_id is required")
        info = await asyncio.to_thread(runtime.load, model_id)
        return {
            "active_model_id": runtime.model_id,
            "active_model": info,
            "models": service.models(),
        }

    @app.post("/api/studio/tokenize")
    def tokenize(payload: dict[str, Any]) -> dict[str, Any]:
        prompt = payload.get("prompt")
        if not isinstance(prompt, str):
            raise HTTPException(status_code=422, detail="prompt must be a string")
        try:
            engine = runtime.engine()
        except HTTPException:
            return {"tokens": None, "max_seq_len": None}
        if not prompt:
            return {"tokens": 0, "max_seq_len": engine.max_seq_len}
        return {
            "tokens": len(engine.encode_prompt(prompt)),
            "max_seq_len": engine.max_seq_len,
        }

    @app.post("/api/studio/generate", response_model=None)
    async def generate_endpoint(
        request: StudioGenerateRequest,
    ) -> dict[str, Any] | StreamingResponse:
        if request.model_id and request.model_id != runtime.model_id:
            await asyncio.to_thread(runtime.load, request.model_id)
        engine = runtime.engine()
        try:
            prompt_tokens = engine.encode_prompt(request.prompt)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to encode prompt: {exc}") from exc
        engine.check_length(prompt_tokens, request.max_new_tokens)
        model_id = runtime.model_id
        model_name = engine.model_name

        if not request.stream:
            start = time.perf_counter()
            try:
                text, finish_reason = await asyncio.to_thread(engine.generate_text, request, prompt_tokens)
            except HTTPException:
                raise
            except Exception as exc:
                log.exception("Studio generation failed")
                raise HTTPException(status_code=500, detail=f"Generation failed: {exc}") from exc
            elapsed = time.perf_counter() - start
            completion_tokens = len(engine.tokenizer.encode(text, allow_special=False)) if text else 0
            return {
                "model_id": model_id,
                "model_name": model_name,
                "text": text,
                "finish_reason": finish_reason,
                "prompt_tokens": len(prompt_tokens),
                "completion_tokens": completion_tokens,
                "elapsed_ms": round(elapsed * 1000, 1),
            }

        def events() -> Iterator[str]:
            start = time.perf_counter()
            parts: list[str] = []
            finish_reason = "length"
            try:
                for delta, reason in engine.stream_text_events(request, prompt_tokens):
                    if delta:
                        parts.append(delta)
                        yield _sse_event({"type": "delta", "text": delta})
                    if reason is not None:
                        finish_reason = reason
                text = "".join(parts)
                completion_tokens = len(engine.tokenizer.encode(text, allow_special=False)) if text else 0
                elapsed = time.perf_counter() - start
                yield _sse_event(
                    {
                        "type": "done",
                        "text": text,
                        "finish_reason": finish_reason,
                        "prompt_tokens": len(prompt_tokens),
                        "completion_tokens": completion_tokens,
                        "elapsed_ms": round(elapsed * 1000, 1),
                        "model_id": model_id,
                        "model_name": model_name,
                    }
                )
            except Exception as exc:  # pragma: no cover - defensive
                log.exception("Studio streaming generation failed")
                yield _sse_event({"type": "error", "error": str(exc)})
            yield "data: [DONE]\n\n"

        return StreamingResponse(events(), media_type="text/event-stream")

    @app.post("/api/studio/validate")
    def validate_config(payload: dict[str, Any]) -> dict[str, Any]:
        return service.validate(payload)

    @app.post("/api/studio/train")
    def start_training(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            job = service.start_training(payload)
        except StudioValidationError as exc:
            raise HTTPException(
                status_code=422,
                detail={"message": str(exc), "errors": exc.errors},
            ) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except OSError as exc:
            raise HTTPException(status_code=500, detail=f"Could not start training: {exc}") from exc
        return {"job": job}

    @app.get("/api/studio/train/status")
    def train_status(job_id: str | None = Query(default=None)) -> dict[str, Any]:
        return {"job": service.jobs.status(job_id)}

    @app.post("/api/studio/train/stop")
    def stop_training() -> dict[str, Any]:
        return {"job": service.jobs.stop()}

    @app.get("/api/studio/benchmarks")
    def benchmarks() -> dict[str, Any]:
        return service.evidence()

    return app
