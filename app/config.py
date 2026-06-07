"""Application configuration.

Settings are loaded from environment variables (or a `.env` file at the repo
root) using pydantic-settings. All keys have safe defaults so the app can
start with zero config for local dev.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


# Devices we accept. "" means auto-detect (use GPU if paddle finds CUDA).
Device = Literal["", "cpu", "gpu"]

# ``maximum`` enables Paddle doc orientation + unwarp and a higher OCR resize floor
# for difficult camera captures (slower, more RAM). ``balanced`` is faster.
OcrQualityPreset = Literal["balanced", "maximum"]


class Settings(BaseSettings):
    """Runtime settings for the OCR API."""

    # File upload size cap. Anything larger is rejected with HTTP 413.
    # 10 MB is plenty for a passport scan; raise if you accept multi-page PDFs.
    max_file_size: int = Field(default=10 * 1024 * 1024, alias="OCR_MAX_FILE_SIZE")

    # Force a device. Empty string means: let PaddleOCR choose (GPU if avail).
    device: Device = Field(default="", alias="OCR_DEVICE")

    # PaddleOCR language pack. In PaddleOCR 3.5+, "latin" is not a valid
    # language key, so we default to "en". The OCR engine maps legacy
    # "latin" -> "en" for backward compatibility.
    lang: str = Field(default="en", alias="OCR_LANG")

    # Server bind defaults (used by helper run scripts; uvicorn flags win).
    host: str = Field(default="0.0.0.0", alias="OCR_HOST")
    port: int = Field(default=8000, alias="OCR_PORT")

    # Longest image side before OCR (decode can be larger; we downscale here).
    # Lower default improves CPU latency significantly on laptop-class hardware.
    ocr_max_side: int = Field(default=1800, ge=800, le=8000, alias="OCR_MAX_SIDE")

    # Reject decompressed images larger than this (width * height). Mitigates
    # decompression bombs and accidental huge panoramas.
    max_decode_pixels: int = Field(
        default=40_000_000,
        ge=1_000_000,
        le=200_000_000,
        alias="OCR_MAX_DECODE_PIXELS",
    )

    # Reject images whose shorter side is below this after decode (noise / icons).
    min_image_short_edge: int = Field(
        default=64,
        ge=16,
        le=512,
        alias="OCR_MIN_IMAGE_SHORT_EDGE",
    )

    # ``maximum``: production-oriented accuracy (Paddle doc preprocess + higher
    # resize floor). ``balanced``: faster; still ICAO MRZ + full VIZ heuristics.
    ocr_quality_preset: OcrQualityPreset = Field(
        default="balanced",
        alias="OCR_QUALITY_PRESET",
    )

    # PaddleOCR 3.x doc-orientation + unwarp (additive with ``maximum`` preset).
    # Set true to force on even when preset is ``balanced``.
    ocr_internal_doc_preprocess: bool = Field(
        default=False,
        alias="OCR_INTERNAL_DOC_PREPROCESS",
    )

    def effective_ocr_max_side(self) -> int:
        """Longest side for ``resize_for_ocr`` (``maximum`` preset raises the floor)."""
        if self.ocr_quality_preset == "maximum":
            return max(self.ocr_max_side, 2400)
        return self.ocr_max_side

    def effective_internal_doc_preprocess(self) -> bool:
        """Whether Paddle doc orientation + unwarp should run."""
        if self.ocr_quality_preset == "maximum":
            return True
        return self.ocr_internal_doc_preprocess

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        # Allow extra env vars in the user's shell without raising.
        extra="ignore",
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance.

    Cached so we read env once per process. Tests can call
    `get_settings.cache_clear()` to force a reload.
    """
    return Settings()
