"""Image preprocessing for the OCR pipeline.

We do *just enough* to give PaddleOCR a good shot:
  1. Decode bytes (with EXIF orientation applied) - in utils.images
  2. Auto-rotate to the upright orientation (passport scans / phone photos
     come in any of 0/90/180/270 degrees).
  3. Mild contrast normalisation only when the image is dark.

Modern OCR models prefer the original pixels - we deliberately avoid
aggressive thresholding, sharpening, or binarisation which usually hurt.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import cv2
import numpy as np

from app.utils.images import rotate_bgr


# A line is "MRZ-shaped" if it's all uppercase letters / digits / `<`,
# at least 25 chars long. We use this as a cheap signal for orientation
# detection: the upright version of a passport has many such lines.
_MRZ_LINE_RE = re.compile(r"^[A-Z0-9<]{25,}$")


@dataclass
class OrientResult:
    """Outcome of orientation detection."""

    image: np.ndarray   # the (possibly rotated) BGR image
    angle: int          # rotation applied: 0, 90, 180 or 270
    score: float        # higher is better; for diagnostics


def normalise_lighting(image: np.ndarray) -> np.ndarray:
    """Light contrast boost for dark photos.

    We compute the mean luminance and only apply CLAHE (a gentle adaptive
    histogram equalisation) when the image looks under-exposed. Doing this
    unconditionally tends to make already-good photos worse, so we keep it
    conservative.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mean = float(gray.mean())
    # Threshold tuned by eye on the sample set: anything brighter than 110
    # tends to be fine without help.
    if mean >= 110:
        return image

    # Apply CLAHE on the L channel of LAB so we don't shift the colours.
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def _orientation_score(ocr_lines: list[tuple[str, float]]) -> float:
    """Score how 'upright passport-like' a set of OCR lines looks.

    Prefer lots of high-confidence text, with extra weight for MRZ-shaped
    lines (which only read correctly when the image is upright).
    """
    if not ocr_lines:
        return 0.0

    base = sum(score for _text, score in ocr_lines)
    mrz_bonus = sum(
        2.0 * score
        for text, score in ocr_lines
        if _MRZ_LINE_RE.match(text.strip())
    )
    return base + mrz_bonus


def auto_orient(image: np.ndarray, ocr_fn) -> OrientResult:
    """Pick the rotation that yields the most text / strongest MRZ.

    We try 0, 90, 180, 270 and take the best. `ocr_fn` is a callable taking
    a BGR numpy image and returning a list of `(text, confidence)` pairs.
    Passing the OCR engine in keeps this module easy to unit-test with a
    fake.

    Short-circuit: if the 0-degree pass already found at least one MRZ-shaped
    line, we trust the EXIF result and skip the other rotations. This saves
    ~3x latency for the common case of upright phone photos.
    """
    angles = [0, 90, 180, 270]
    results: list[OrientResult] = []

    for angle in angles:
        rotated = rotate_bgr(image, angle)
        lines = ocr_fn(rotated)
        score = _orientation_score(lines)
        results.append(OrientResult(image=rotated, angle=angle, score=score))

        if angle == 0 and any(_MRZ_LINE_RE.match(t.strip()) for t, _s in lines):
            # Already upright; no need to try the other angles.
            return results[0]

    return max(results, key=lambda r: r.score)


def _mrz_band_score(image: np.ndarray) -> float:
    """Cheap orientation score based on MRZ-like text density at the bottom.

    Instead of running OCR multiple times, we estimate how text-like the lower
    part of the document is. Real passport/TD pages usually have dense MRZ-like
    horizontal strokes near the bottom, so the right orientation should produce
    a stronger edge concentration in that region.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    # Focus on the lower 40% where MRZ normally lives.
    y0 = int(h * 0.6)
    band = gray[y0:, :]
    if band.size == 0:
        return 0.0

    # Horizontal gradient magnitude catches text strokes cheaply.
    grad = cv2.Sobel(band, cv2.CV_32F, 1, 0, ksize=3)
    mag = cv2.convertScaleAbs(grad)
    # Threshold to keep strong stroke edges only.
    _, bw = cv2.threshold(mag, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Score combines density and row-wise variation (text lines create peaks).
    density = float(bw.mean()) / 255.0
    row_profile = bw.mean(axis=1)
    variation = float(np.std(row_profile)) / 255.0
    # Slightly favour landscape-ish layout for passport pages.
    aspect_bonus = 0.05 if w >= h else 0.0
    return density + variation + aspect_bonus


def auto_orient_fast(image: np.ndarray) -> OrientResult:
    """Fast orientation chooser without extra OCR passes.

    Tries only 0/90/180/270 with a cheap image-based MRZ band score.
    This keeps latency stable and avoids repeated heavy model inference.
    """
    best: OrientResult | None = None
    for angle in (0, 90, 180, 270):
        rotated = rotate_bgr(image, angle)
        score = _mrz_band_score(rotated)
        result = OrientResult(image=rotated, angle=angle, score=score)
        if best is None or result.score > best.score:
            best = result
    assert best is not None
    return best


def resize_for_ocr(image: np.ndarray, max_side: int = 2200) -> np.ndarray:
    """Downscale oversized images before OCR to avoid native runtime crashes.

    Some very large phone photos can trigger unstable native paths in OCR
    backends on Windows. Keeping the max side bounded also improves latency
    with minimal OCR quality loss for document images.
    """
    h, w = image.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return image
    scale = max_side / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
