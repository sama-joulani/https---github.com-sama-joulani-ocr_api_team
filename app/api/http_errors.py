"""Structured HTTP errors for production clients.

Starlette wraps ``HTTPException.detail`` under a top-level ``"detail"`` key
when ``detail`` is a string. Passing a dict and using the handler in
``main.py`` yields a flat JSON body: ``{"detail": "<human>", "code": "<id>"}``.
"""

from __future__ import annotations

from fastapi import HTTPException, status


def problem(
    status_code: int,
    *,
    code: str,
    detail: str,
) -> HTTPException:
    """Build an HTTPException whose JSON body is flat ``detail`` + ``code``."""
    return HTTPException(
        status_code=status_code,
        detail={"detail": detail, "code": code},
    )


def bad_request(code: str, detail: str) -> HTTPException:
    return problem(status.HTTP_400_BAD_REQUEST, code=code, detail=detail)


def payload_too_large(code: str, detail: str) -> HTTPException:
    return problem(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, code=code, detail=detail)


def unsupported_media_type(code: str, detail: str) -> HTTPException:
    return problem(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, code=code, detail=detail)


def ocr_processing_failed(detail: str) -> HTTPException:
    """Upstream OCR or CV failed after the image was accepted."""
    return problem(
        status.HTTP_502_BAD_GATEWAY,
        code="ocr_processing_failed",
        detail=detail,
    )
