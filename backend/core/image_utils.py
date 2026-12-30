"""Shared image encoding and decoding helpers for CV, Virtual Try-On, and VLM services."""

from __future__ import annotations

import base64
from pathlib import Path

import cv2
import numpy as np


def bgr_to_data_url(bgr: np.ndarray | None, quality: int = 88) -> str | None:
    """Encode an OpenCV BGR ndarray as a JPEG base64 data URL."""
    if bgr is None:
        return None
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return None
    b64 = base64.b64encode(buf).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def data_url_to_bgr(data_url: str | None) -> np.ndarray | None:
    """Decode a base64 or data URL image into an OpenCV BGR ndarray."""
    if not data_url or not isinstance(data_url, str):
        return None
    if "," in data_url:
        _, encoded = data_url.split(",", 1)
    else:
        encoded = data_url
    try:
        raw = base64.b64decode(encoded)
        arr = np.frombuffer(raw, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except Exception:
        return None


def file_to_data_url(path: Path | str | None) -> str | None:
    """Read an image file from disk and return it as a JPEG base64 data URL."""
    if not path:
        return None
    p = Path(path)
    if not p.exists() or not p.is_file():
        return None
    img = cv2.imread(str(p))
    return bgr_to_data_url(img)


def decode_data_url_bytes(data_url: str) -> tuple[bytes, str]:
    """
    Decode a data URL or raw base64 string into (raw_bytes, mime_type).
    Raises ValueError on malformed base64.
    """
    mime_type = "image/jpeg"
    if "," in data_url:
        header, b64_part = data_url.split(",", 1)
        if header.startswith("data:") and ";" in header:
            extracted_mime = header[5:].split(";", 1)[0].strip()
            if extracted_mime:
                mime_type = extracted_mime
    else:
        b64_part = data_url
    raw = base64.b64decode(b64_part)
    return raw, mime_type
