"""FastAPI dependencies."""

from __future__ import annotations

from fastapi import Request

from app.services.ocr_engine import OcrEngine


def get_ocr_engine(request: Request) -> OcrEngine:
    """Return the per-process OCR engine stashed on app state at startup."""
    engine = getattr(request.app.state, "ocr_engine", None)
    if engine is None:
        # This shouldn't happen in normal operation - lifespan loads it.
        raise RuntimeError("OCR engine not initialised")
    return engine
