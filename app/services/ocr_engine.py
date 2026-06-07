"""Thin wrapper around PaddleOCR.

PaddleOCR loads weights into memory once and is then reusable for many
images. We hide the version-specific result format behind a tiny adapter
so the rest of the codebase only ever sees a clean list of `OcrLine`s.

Tested against PaddleOCR 3.x (PP-OCRv5). The wrapper falls back to the
legacy `ocr()` method if `predict()` is missing, which keeps it working
on slightly older 3.x point releases.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from app.config import Settings


log = logging.getLogger(__name__)


# A single OCR result: one line of text with its confidence and polygon.
@dataclass
class OcrLine:
    text: str
    score: float
    # 4 corners of the polygon, each (x, y) in pixels. Top-left, top-right,
    # bottom-right, bottom-left, as PaddleOCR returns them.
    bbox: list[tuple[float, float]] = field(default_factory=list)

    @property
    def cx(self) -> float:
        """Centre X of the bbox (handy for label/value layout heuristics)."""
        return sum(p[0] for p in self.bbox) / 4.0 if self.bbox else 0.0

    @property
    def cy(self) -> float:
        """Centre Y of the bbox."""
        return sum(p[1] for p in self.bbox) / 4.0 if self.bbox else 0.0

    @property
    def x_min(self) -> float:
        return min(p[0] for p in self.bbox) if self.bbox else 0.0

    @property
    def x_max(self) -> float:
        return max(p[0] for p in self.bbox) if self.bbox else 0.0

    @property
    def y_min(self) -> float:
        return min(p[1] for p in self.bbox) if self.bbox else 0.0

    @property
    def y_max(self) -> float:
        return max(p[1] for p in self.bbox) if self.bbox else 0.0


class OcrEngine:
    """Singleton wrapper around a PaddleOCR instance."""

    def __init__(
        self,
        paddle_ocr: Any,
        *,
        internal_doc_preprocess: bool = False,
    ) -> None:
        # We accept the underlying PaddleOCR object via the constructor so
        # tests can inject a fake. Use `from_settings` for the real thing.
        self._ocr = paddle_ocr
        self._internal_doc_preprocess = internal_doc_preprocess

    @classmethod
    def from_settings(cls, settings: Settings) -> "OcrEngine":
        """Build a real PaddleOCR engine from app settings.

        Importing PaddleOCR is expensive (and triggers paddle's lazy CUDA
        probe), so we do it inside this factory rather than at module load.
        """
        from paddleocr import PaddleOCR  # local import: heavy

        # Backward compatibility: our config historically used "latin", but
        # PaddleOCR 3.5 expects "en" for English/Latin-script OCR.
        lang = "en" if settings.lang.strip().lower() == "latin" else settings.lang
        use_doc = settings.effective_internal_doc_preprocess()
        kwargs: dict[str, Any] = {
            "lang": lang,
            "use_doc_orientation_classify": use_doc,
            "use_doc_unwarping": use_doc,
        }
        # Only pass `device` if the user pinned one. Empty string means
        # "let PaddleOCR auto-detect", which is its default.
        if settings.device:
            kwargs["device"] = settings.device

        log.info("Instantiating PaddleOCR with %s", kwargs)
        ocr = PaddleOCR(**kwargs)
        return cls(ocr, internal_doc_preprocess=use_doc)

    # -- recognition -------------------------------------------------------

    def recognize(self, image: np.ndarray) -> list[OcrLine]:
        """Run OCR on a BGR numpy image and return clean `OcrLine`s."""
        # PaddleOCR 3.x uses `predict`; 2.x used `ocr`. Try the newer first.
        if hasattr(self._ocr, "predict"):
            if self._internal_doc_preprocess:
                raw = self._ocr.predict(image)
            else:
                raw = self._ocr.predict(
                    image,
                    use_doc_orientation_classify=False,
                    use_doc_unwarping=False,
                )
            return _parse_v3_result(raw)

        # Legacy fallback. We disable angle classification because we
        # already auto-orient upstream.
        raw = self._ocr.ocr(image, cls=False)
        return _parse_v2_result(raw)

    def text_and_score(self, image: np.ndarray) -> list[tuple[str, float]]:
        """Lightweight (text, score) view used by the orientation detector."""
        return [(line.text, line.score) for line in self.recognize(image)]


# -- result parsers --------------------------------------------------------


def _parse_v3_result(raw: Any) -> list[OcrLine]:
    """Normalise PaddleOCR 3.x predict() output into OcrLines.

    The 3.x API returns a list of result objects (one per input image). Each
    result is a dict-like with `rec_texts`, `rec_scores`, `rec_polys`. We
    handle a couple of variants because the exact key names changed across
    minor releases.
    """
    lines: list[OcrLine] = []
    if not raw:
        return lines

    for result in raw:
        # `result` can be a dict, a Result object exposing dict-like access,
        # or have a `.json` attribute. We treat it dict-like.
        data = result if isinstance(result, dict) else getattr(result, "json", result)
        if hasattr(data, "get"):
            texts = data.get("rec_texts") or data.get("texts") or []
            scores = data.get("rec_scores") or data.get("scores") or []
            polys = data.get("rec_polys") or data.get("dt_polys") or data.get("polys") or []
        else:
            texts = getattr(data, "rec_texts", []) or []
            scores = getattr(data, "rec_scores", []) or []
            polys = getattr(data, "rec_polys", []) or getattr(data, "dt_polys", []) or []

        for i, text in enumerate(texts):
            score = float(scores[i]) if i < len(scores) else 0.0
            bbox = _poly_to_corners(polys[i]) if i < len(polys) else []
            lines.append(OcrLine(text=str(text), score=score, bbox=bbox))

    return lines


def _parse_v2_result(raw: Any) -> list[OcrLine]:
    """Normalise PaddleOCR 2.x ocr() output into OcrLines.

    Format: [[ [box, (text, score)], ... ]] for one image.
    """
    lines: list[OcrLine] = []
    if not raw:
        return lines
    pages = raw if isinstance(raw[0], list) else [raw]
    for page in pages:
        if not page:
            continue
        for entry in page:
            if not entry or len(entry) < 2:
                continue
            box, payload = entry[0], entry[1]
            text, score = payload if isinstance(payload, (list, tuple)) else (payload, 0.0)
            lines.append(
                OcrLine(
                    text=str(text),
                    score=float(score),
                    bbox=_poly_to_corners(box),
                )
            )
    return lines


def _poly_to_corners(poly: Any) -> list[tuple[float, float]]:
    """Convert a polygon (numpy array or nested list) to a list of (x,y)."""
    if poly is None:
        return []
    try:
        return [(float(p[0]), float(p[1])) for p in poly]
    except (TypeError, IndexError):
        return []
