"""FastAPI application entry point.

Loads the OCR engine once on startup (it's heavy, ~hundreds of MB), keeps it
in app state for the lifetime of the process, and exposes the API routes.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.requests import Request
from starlette.responses import JSONResponse

from app.api.routes import router
from app.config import get_settings
from app.services.ocr_engine import OcrEngine


# Basic stdout logging. Replace with structured logging in prod if desired.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s - %(message)s",
)
log = logging.getLogger("ocr_api")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Application lifespan: load the OCR engine at startup, release at exit.

    Loading PaddleOCR pulls weights from disk (or downloads them on first run)
    and is too slow to do per-request. We do it once here and stash the
    instance on `app.state` so request handlers can fetch it via a
    dependency.
    """
    settings = get_settings()
    log.info(
        "Loading OCR engine (lang=%s, device=%s, quality_preset=%s)",
        settings.lang,
        settings.device or "auto",
        settings.ocr_quality_preset,
    )
    engine = OcrEngine.from_settings(settings)
    app.state.ocr_engine = engine
    log.info("OCR engine ready")
    try:
        yield
    finally:
        # Nothing to free explicitly, but keep the hook for future use.
        log.info("Shutting down")


app = FastAPI(
    title="Local Passport OCR API",
    description=(
        "Local OCR service for passports and travel documents. "
        "Uses PaddleOCR PP-OCRv5 plus a custom ICAO 9303 MRZ parser."
    ),
    version="0.1.0",
    lifespan=lifespan,
)


@app.exception_handler(StarletteHTTPException)
async def _http_exception_handler(
    _request: Request, exc: StarletteHTTPException
) -> JSONResponse:
    """Flat JSON errors: ``{"detail": "...", "code": "..."}``."""
    if isinstance(exc.detail, dict) and "code" in exc.detail and "detail" in exc.detail:
        return JSONResponse(status_code=exc.status_code, content=exc.detail)
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "detail": str(exc.detail),
            "code": f"http_{exc.status_code}",
        },
    )


@app.exception_handler(RequestValidationError)
async def _validation_exception_handler(
    _request: Request, exc: RequestValidationError
) -> JSONResponse:
    return JSONResponse(
        status_code=422,
        content={
            "detail": "request validation failed",
            "code": "validation_error",
            "errors": exc.errors(),
        },
    )


@app.exception_handler(Exception)
async def _unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
    log.exception("Unhandled server error")
    return JSONResponse(
        status_code=500,
        content={
            "detail": "Internal server error",
            "code": "internal_error",
        },
    )


app.include_router(router)
