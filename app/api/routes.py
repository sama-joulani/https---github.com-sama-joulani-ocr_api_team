"""API routes.

Three endpoints:
  - POST /v1/passport : specialised passport / travel-document extraction
  - POST /v1/ocr      : generic OCR (text + bounding boxes)
  - GET /health       : readiness + configuration snapshot

Both POST endpoints accept a single multipart `file` upload.
"""

from __future__ import annotations

import logging
import time

import numpy as np
from fastapi import APIRouter, Depends, File, UploadFile

from app.api.deps import get_ocr_engine
from app.api.http_errors import (
    bad_request,
    ocr_processing_failed,
    payload_too_large,
    unsupported_media_type,
)
from app.config import get_settings
from app.schemas.document import (
    ErrorResponse,
    MrzChecksModel,
    MrzModel,
    OcrLineModel,
    OcrResult,
    PassportFields,
    PassportResult,
)
from app.services.extractor import extract_viz, merge
from app.services.mrz import find_mrz_lines, parse_mrz
from app.services.ocr_engine import OcrEngine
from app.services.passport_quality import collect_passport_warnings, mean_ocr_confidence
from app.services.preprocess import auto_orient_fast, normalise_lighting, resize_for_ocr
from app.utils.images import decode_bytes_to_bgr


log = logging.getLogger(__name__)
router = APIRouter()


_ACCEPTED_MIMES = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/webp",
    "image/bmp",
    "image/tiff",
    "application/octet-stream",
}


async def _read_upload(file: UploadFile) -> bytes:
    settings = get_settings()
    if file.content_type and file.content_type not in _ACCEPTED_MIMES:
        if not file.content_type.startswith("image/"):
            raise unsupported_media_type(
                "unsupported_content_type",
                f"unsupported content-type: {file.content_type}",
            )

    data = await file.read()
    if len(data) == 0:
        raise bad_request("empty_upload", "empty upload")
    if len(data) > settings.max_file_size:
        raise payload_too_large(
            "file_too_large",
            f"file exceeds {settings.max_file_size} bytes",
        )
    return data


def _decode(data: bytes) -> np.ndarray:
    settings = get_settings()
    try:
        return decode_bytes_to_bgr(
            data,
            max_pixels=settings.max_decode_pixels,
            min_short_edge=settings.min_image_short_edge,
        )
    except ValueError as exc:
        raise bad_request("invalid_image", str(exc)) from exc
    except Exception as exc:
        raise bad_request(
            "image_decode_failed",
            f"could not decode image: {exc}",
        ) from exc


# ---- Health -------------------------------------------------------------


@router.get("/health")
def health(engine: OcrEngine = Depends(get_ocr_engine)) -> dict:
    """Readiness probe plus a small non-secret config snapshot for ops."""
    _ = engine
    s = get_settings()
    return {
        "status": "ok",
        "ocr": {
            "lang": s.lang,
            "quality_preset": s.ocr_quality_preset,
            "device": s.device or "auto",
        },
    }


# ---- Passport / TD ------------------------------------------------------


@router.post(
    "/v1/passport",
    response_model=PassportResult,
    responses={
        400: {"model": ErrorResponse},
        413: {"model": ErrorResponse},
        415: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        502: {"model": ErrorResponse},
    },
    summary="Extract structured fields from a passport or travel document",
)
async def extract_passport(
    file: UploadFile = File(..., description="Image of a passport bio page or travel document"),
    engine: OcrEngine = Depends(get_ocr_engine),
) -> PassportResult:
    """Pipeline:
      1. decode + EXIF orient
      2. auto-rotate (try 0/90/180/270)
      3. run OCR
      4. find MRZ + parse ICAO 9303 (TD3 / TD2 / TD1)
      5. extract VIZ fields by labels (multi-language)
      6. merge MRZ + VIZ
    """
    started = time.perf_counter()
    settings = get_settings()

    raw = await _read_upload(file)
    image = _decode(raw)
    try:
        image = normalise_lighting(image)
        image = resize_for_ocr(image, max_side=settings.effective_ocr_max_side())
        orient = auto_orient_fast(image)
        image = orient.image
        lines = engine.recognize(image)
    except MemoryError:
        log.exception("Out of memory during passport preprocessing or OCR")
        raise ocr_processing_failed(
            "Out of memory while processing this image; try a smaller resolution."
        ) from None
    except Exception as exc:
        log.exception("Passport pipeline failed before or during OCR")
        raise ocr_processing_failed(f"processing failed: {exc}") from exc

    h = image.shape[0]
    mrz_candidates = find_mrz_lines(lines, h)
    mrz = parse_mrz([c.text for c in mrz_candidates]) if mrz_candidates else None

    viz = extract_viz(lines)
    merged = merge(mrz, viz)

    fields = PassportFields(**merged.__dict__)

    mrz_model = None
    if mrz is not None:
        mrz_model = MrzModel(
            raw=mrz.raw,
            format=mrz.format,
            valid=mrz.valid,
            checks=MrzChecksModel(**mrz.checks.__dict__),
        )

    conf = mean_ocr_confidence(lines)
    warnings = collect_passport_warnings(
        lines=lines,
        mean_confidence=conf,
        mrz=mrz,
        fields=fields,
    )

    return PassportResult(
        fields=fields,
        mrz=mrz_model,
        confidence=round(conf, 3),
        processing_ms=int((time.perf_counter() - started) * 1000),
        rotation_applied=orient.angle,
        warnings=warnings,
    )


# ---- Generic OCR --------------------------------------------------------


@router.post(
    "/v1/ocr",
    response_model=OcrResult,
    responses={
        400: {"model": ErrorResponse},
        413: {"model": ErrorResponse},
        415: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        502: {"model": ErrorResponse},
    },
    summary="Generic OCR: returns text and bounding boxes for any document",
)
async def extract_ocr(
    file: UploadFile = File(..., description="Any image file"),
    engine: OcrEngine = Depends(get_ocr_engine),
) -> OcrResult:
    """Run OCR and return all detected lines. No domain-specific parsing."""
    started = time.perf_counter()
    settings = get_settings()

    raw = await _read_upload(file)
    image = _decode(raw)
    try:
        image = normalise_lighting(image)
        image = resize_for_ocr(image, max_side=settings.effective_ocr_max_side())
        orient = auto_orient_fast(image)
        image = orient.image
        lines = engine.recognize(image)
    except MemoryError:
        log.exception("Out of memory during OCR")
        raise ocr_processing_failed(
            "Out of memory while processing this image; try a smaller resolution."
        ) from None
    except Exception as exc:
        log.exception("OCR endpoint failed")
        raise ocr_processing_failed(f"processing failed: {exc}") from exc

    line_models = [
        OcrLineModel(text=l.text, score=l.score, bbox=[list(p) for p in l.bbox])
        for l in lines
    ]

    return OcrResult(
        text="\n".join(l.text for l in lines),
        lines=line_models,
        processing_ms=int((time.perf_counter() - started) * 1000),
        rotation_applied=orient.angle,
    )
