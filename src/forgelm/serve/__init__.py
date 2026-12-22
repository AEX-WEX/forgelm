"""FastAPI inference service for exported ForgeLM models."""

from forgelm.serve.app import InferenceEngine, create_app

__all__ = ["InferenceEngine", "create_app"]
