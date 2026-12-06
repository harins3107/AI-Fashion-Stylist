"""
Stage 6 — Photo upload.

Accepts face or full-body photos and returns a validated image path / array.
Analysis is NOT done here — callers use the same pipelines as camera capture:

  Upload Face Photo  → analyze_face(image)
  Upload Body Photo  → analyze_body(image)

Accepted formats: JPG, JPEG, PNG, WEBP
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
UploadKind = Literal["face", "body"]


@dataclass
class UploadResult:
    """Outcome of selecting / validating an uploaded photo."""

    ok: bool
    kind: UploadKind
    path: Path | None
    image_bgr: np.ndarray | None
    message: str


def is_allowed_image(path: Path) -> bool:
    return path.suffix.lower() in ALLOWED_EXTENSIONS


def validate_image_file(path: str | Path, kind: UploadKind = "face") -> UploadResult:
    """
    Check extension + readable image decode.

    Returns UploadResult with loaded BGR image on success.
    """
    p = Path(path)
    if not p.exists():
        return UploadResult(
            ok=False,
            kind=kind,
            path=p,
            image_bgr=None,
            message=f"File not found: {p}",
        )
    if not p.is_file():
        return UploadResult(
            ok=False,
            kind=kind,
            path=p,
            image_bgr=None,
            message=f"Not a file: {p}",
        )
    if not is_allowed_image(p):
        return UploadResult(
            ok=False,
            kind=kind,
            path=p,
            image_bgr=None,
            message=(
                f"Unsupported format '{p.suffix}'. "
                f"Please upload JPG, JPEG, PNG, or WEBP."
            ),
        )

    # IMREAD_UNCHANGED then convert so WEBP/PNG with alpha still work
    img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if img is None:
        return UploadResult(
            ok=False,
            kind=kind,
            path=p,
            image_bgr=None,
            message=(
                "Could not read the image. "
                "The file may be corrupted or not a real image."
            ),
        )

    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.ndim == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

    label = "face" if kind == "face" else "full-body"
    return UploadResult(
        ok=True,
        kind=kind,
        path=p,
        image_bgr=img,
        message=f"{label.capitalize()} photo loaded: {p.name}",
    )


def pick_image_dialog(
    kind: UploadKind = "face",
    initial_dir: str | Path | None = None,
) -> Path | None:
    """
    Open a native file dialog (tkinter). Returns selected path or None if cancelled.
    """
    try:
        import tkinter as tk
        from tkinter import filedialog

        title = (
            "Upload Face Photo"
            if kind == "face"
            else "Upload Full Body Photo"
        )
        filetypes = [
            ("Image files", "*.jpg *.jpeg *.png *.webp *.JPG *.JPEG *.PNG *.WEBP"),
            ("JPEG", "*.jpg *.jpeg *.JPG *.JPEG"),
            ("PNG", "*.png *.PNG"),
            ("WEBP", "*.webp *.WEBP"),
            ("All files", "*.*"),
        ]

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        try:
            path = filedialog.askopenfilename(
                title=title,
                initialdir=str(initial_dir) if initial_dir else None,
                filetypes=filetypes,
            )
        finally:
            root.destroy()

        return Path(path) if path else None
    except Exception:
        return None


def upload_photo(
    kind: UploadKind,
    path: str | Path | None = None,
    use_dialog: bool = True,
    initial_dir: str | Path | None = None,
) -> UploadResult:
    """
    Resolve a photo either from an explicit path or a file dialog / prompt.

    Parameters
    ----------
    kind : "face" | "body"
    path : optional filesystem path (skips dialog when provided)
    use_dialog : try native file picker when path is None
    """
    selected: Path | None
    if path is not None:
        selected = Path(path)
    elif use_dialog:
        selected = pick_image_dialog(kind=kind, initial_dir=initial_dir)
        if selected is None:
            # Fallback: console path entry (headless / no tk / dialog cancelled)
            label = "face" if kind == "face" else "full-body"
            try:
                typed = input(
                    f"Enter path to {label} photo (JPG/JPEG/PNG/WEBP), or blank to cancel: "
                ).strip().strip('"').strip("'")
            except (KeyboardInterrupt, EOFError):
                typed = ""
            if not typed:
                return UploadResult(
                    ok=False,
                    kind=kind,
                    path=None,
                    image_bgr=None,
                    message="Upload cancelled.",
                )
            selected = Path(typed)
    else:
        return UploadResult(
            ok=False,
            kind=kind,
            path=None,
            image_bgr=None,
            message="No image path provided.",
        )

    return validate_image_file(selected, kind=kind)
