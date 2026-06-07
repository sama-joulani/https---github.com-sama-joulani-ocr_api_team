"""Small image helpers shared across services.

Kept as pure functions so they're easy to unit-test.
"""

from __future__ import annotations

import io

import cv2
import numpy as np
from PIL import Image, ImageOps


def decode_bytes_to_bgr(
    data: bytes,
    *,
    max_pixels: int = 50_000_000,
    min_short_edge: int = 0,
) -> np.ndarray:
    """Decode raw upload bytes into a BGR numpy image.

    We go through PIL first so we can honour EXIF orientation (phones save
    rotated photos with an EXIF tag rather than rotating the pixels). Then
    we hand the array to OpenCV-friendly BGR layout.

    ``max_pixels`` rejects absurdly large decoded bitmaps (decompression bombs).
    ``min_short_edge`` rejects tiny crops that cannot carry a passport (0 = off).
    """
    if not data:
        raise ValueError("empty file")

    # PIL handles JPEG/PNG/WebP/etc. and gives us EXIF for free.
    img = Image.open(io.BytesIO(data))
    img = ImageOps.exif_transpose(img)  # apply EXIF rotation, if any
    img = img.convert("RGB")  # drop alpha, normalise to 3 channels

    arr = np.array(img)  # RGB
    h, w = int(arr.shape[0]), int(arr.shape[1])
    if min_short_edge > 0 and min(h, w) < min_short_edge:
        raise ValueError(f"image too small after decode ({w}x{h}); min short edge is {min_short_edge}")
    if h * w > max_pixels:
        raise ValueError(
            f"image has too many pixels ({h * w}); maximum is {max_pixels} (width × height)"
        )
    # Convert to BGR for OpenCV / PaddleOCR (which both expect BGR by default).
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def rotate_bgr(image: np.ndarray, angle: int) -> np.ndarray:
    """Rotate a BGR image by 0/90/180/270 degrees losslessly.

    cv2.rotate is faster and simpler than warpAffine for these multiples.
    """
    if angle % 360 == 0:
        return image
    if angle == 90:
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    if angle == 180:
        return cv2.rotate(image, cv2.ROTATE_180)
    if angle == 270:
        return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    raise ValueError(f"unsupported angle: {angle}")
