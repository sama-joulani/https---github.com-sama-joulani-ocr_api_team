"""Passport / travel-document extraction quality signals.

Used by the API to surface non-fatal issues so clients can retry, re-capture,
or route to manual review without treating HTTP 200 as unconditional success.
"""

from __future__ import annotations

from app.schemas.document import PassportFields
from app.services.mrz import MrzData
from app.services.ocr_engine import OcrLine


def mean_ocr_confidence(lines: list[OcrLine]) -> float:
    if not lines:
        return 0.0
    return sum(l.score for l in lines) / len(lines)


def field_fill_ratio(fields: PassportFields) -> float:
    keys = [
        "document_type",
        "issuing_country",
        "surname",
        "given_names",
        "nationality",
        "date_of_birth",
        "sex",
        "place_of_birth",
        "date_of_issue",
        "date_of_expiry",
        "document_number",
        "issuing_authority",
    ]
    filled = 0
    for k in keys:
        v = getattr(fields, k, None)
        if v is None:
            continue
        if isinstance(v, str) and not v.strip():
            continue
        filled += 1
    return filled / len(keys) if keys else 0.0


def collect_passport_warnings(
    *,
    lines: list[OcrLine],
    mean_confidence: float,
    mrz: MrzData | None,
    fields: PassportFields,
    low_confidence_threshold: float = 0.55,
    sparse_field_threshold: float = 0.35,
) -> list[str]:
    """Return stable machine-oriented warning codes (sorted, deduped)."""
    w: set[str] = set()

    if not lines:
        w.add("no_text_detected")
    elif len(lines) < 6:
        w.add("sparse_ocr")

    if mean_confidence < low_confidence_threshold:
        w.add("low_mean_ocr_confidence")

    if mrz is None:
        w.add("mrz_not_detected")
    elif not mrz.valid:
        w.add("mrz_checksum_mismatch")

    if field_fill_ratio(fields) < sparse_field_threshold:
        w.add("few_structured_fields")

    if mrz is not None and mrz.format == "TD1":
        w.add("td1_layout")

    return sorted(w)
