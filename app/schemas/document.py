"""Pydantic models for API request and response payloads.

These shapes are what the FastAPI handlers return. They're intentionally
flat and small - easier to consume from any client.
"""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


# ---- Passport / Travel-document response --------------------------------


class PassportFields(BaseModel):
    """Final merged structured fields."""

    document_type: str = Field("", description='e.g. "P", "PT", "PD"')
    issuing_country: str = Field("", description="ISO 3166-1 alpha-3, e.g. USA")
    surname: str = ""
    given_names: str = ""
    nationality: str = Field("", description="ISO 3166-1 alpha-3 if known")
    date_of_birth: Optional[str] = Field(None, description="YYYY-MM-DD")
    sex: str = Field(
        "",
        description='ICAO sex: "M", "F", "X" (unspecified/other), or empty',
    )
    place_of_birth: str = ""
    date_of_issue: Optional[str] = Field(None, description="YYYY-MM-DD")
    date_of_expiry: Optional[str] = Field(None, description="YYYY-MM-DD")
    document_number: str = ""
    issuing_authority: str = ""


class MrzChecksModel(BaseModel):
    """Per-field check-digit results from the MRZ."""

    document_number: Optional[bool] = None
    date_of_birth: Optional[bool] = None
    date_of_expiry: Optional[bool] = None
    personal_number: Optional[bool] = None
    composite: Optional[bool] = None


class MrzModel(BaseModel):
    """The MRZ block we recovered, plus check-digit validation results."""

    raw: str = Field("", description="Raw MRZ lines, joined by newline")
    format: str = Field("", description='"TD1", "TD2", or "TD3"')
    valid: bool = Field(False, description="True if all check digits passed")
    checks: MrzChecksModel = Field(default_factory=MrzChecksModel)


class PassportResult(BaseModel):
    """Top-level response from `/v1/passport`."""

    fields: PassportFields
    mrz: Optional[MrzModel] = Field(
        None,
        description="MRZ block, or null if we couldn't find one",
    )
    confidence: float = Field(
        0.0,
        ge=0.0,
        le=1.0,
        description="Aggregate confidence (mean OCR confidence)",
    )
    processing_ms: int = Field(0, ge=0)
    rotation_applied: int = Field(
        0, description="Auto-detected rotation in degrees (0/90/180/270)"
    )
    warnings: list[str] = Field(
        default_factory=list,
        description=(
            "Stable quality / risk codes, e.g. mrz_not_detected, "
            "low_mean_ocr_confidence. Empty when extraction looks strong."
        ),
    )


# ---- Generic OCR response -----------------------------------------------


class OcrLineModel(BaseModel):
    """A single recognised line of text."""

    text: str
    score: float = Field(0.0, ge=0.0, le=1.0)
    bbox: list[list[float]] = Field(
        default_factory=list,
        description="Polygon corners as [[x, y], ...]",
    )


class OcrResult(BaseModel):
    """Top-level response from `/v1/ocr`."""

    text: str = Field(
        "", description="All detected text, one line per OCR result"
    )
    lines: list[OcrLineModel] = Field(default_factory=list)
    processing_ms: int = Field(0, ge=0)
    rotation_applied: int = 0


# ---- Error envelope -----------------------------------------------------


class ErrorResponse(BaseModel):
    """Uniform error shape."""

    detail: str
    code: str = Field(
        default="error",
        description="Stable machine-readable identifier for branching / logging",
    )
