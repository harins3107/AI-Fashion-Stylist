"""
Personal Analysis & Computer Vision Service.

Delegates directly to the existing CV pipelines (`backend.analysis.face`, `body`, `profile`)
and desktop camera capture (`backend.capture.*`) without modifying any CV logic.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2

from backend.core.config import get_settings
from backend.core.image_utils import bgr_to_data_url, data_url_to_bgr, file_to_data_url


def load_sample_image(kind: str = "face", name: str = "portrait") -> dict[str, Any]:
    """Load a test sample image from backend/test_images/<kind>/."""
    backend_root = get_settings().backend_root
    folder = backend_root / "test_images" / kind
    candidates = list(folder.glob(f"{name}.*"))
    if not candidates:
        candidates = list(folder.glob("*.jpg")) + list(folder.glob("*.png"))
    if not candidates:
        return {"ok": False, "error": f"Sample not found: {name}"}

    file_path = candidates[0]
    img = cv2.imread(str(file_path))
    data_url = bgr_to_data_url(img)
    return {"ok": True, "name": file_path.name, "data_url": data_url}


def capture_from_desktop_camera(kind: str = "face") -> dict[str, Any]:
    """Trigger the existing OpenCV desktop camera capture guide."""
    if kind == "face":
        from backend.capture.face_scan import scan_face_from_camera

        scan = scan_face_from_camera()
    else:
        from backend.capture.body_scan import scan_body_from_camera

        scan = scan_body_from_camera()

    if scan.captured and scan.image_bgr is not None:
        return {
            "ok": True,
            "data_url": bgr_to_data_url(scan.image_bgr),
            "message": scan.message,
        }
    return {"ok": False, "message": scan.message or "Capture cancelled."}


def run_skin_tone_pipeline(face_data_url: str | None) -> tuple[int, dict[str, Any]]:
    """Run existing face skin-tone analysis pipeline."""
    face_bgr = data_url_to_bgr(face_data_url)
    if face_bgr is None:
        return 400, {
            "ok": False,
            "error": "Please provide a valid face photo in JPG/PNG/WEBP format.",
        }

    from backend.analysis.face import analyze_face

    res = analyze_face(face_bgr)
    st = res.get("skin_tone") or {}
    if not st.get("success"):
        return 200, {
            "ok": False,
            "error": st.get("error")
            or res.get("error")
            or "Could not detect facial skin region for tone analysis.",
            "quality": res.get("quality"),
        }

    return 200, {
        "ok": True,
        "skin_tone": st,
        "face_shape": res.get("face_shape"),
        "quality": res.get("quality"),
    }


def run_personal_analysis_pipeline(
    face_data_url: str | None,
    body_data_url: str | None,
) -> tuple[int, dict[str, Any]]:
    """Run existing combined Face + Body personal analysis pipeline."""
    face_bgr = data_url_to_bgr(face_data_url)
    body_bgr = data_url_to_bgr(body_data_url)

    if face_bgr is None and body_bgr is None:
        return 400, {
            "ok": False,
            "error": "Provide at least a face image or a body image.",
        }

    from backend.analysis.profile import analyze_person, format_person_profile

    output_dir = get_settings().backend_root / "output" / "personal"
    output_dir.mkdir(parents=True, exist_ok=True)

    profile = analyze_person(
        face_image=face_bgr,
        body_image=body_bgr,
        output_dir=output_dir,
        save_name="ui_personal_analysis",
    )
    formatted_text = format_person_profile(profile)

    face_ann_url = None
    body_ann_url = None
    if profile.get("face_analysis") and profile["face_analysis"].get("annotated_image_path"):
        face_ann_url = file_to_data_url(profile["face_analysis"]["annotated_image_path"])
    if profile.get("body_analysis") and profile["body_analysis"].get("annotated_image_path"):
        body_ann_url = file_to_data_url(profile["body_analysis"]["annotated_image_path"])

    return 200, {
        "ok": True,
        "profile": profile,
        "formatted_text": formatted_text,
        "face_annotated_url": face_ann_url,
        "body_annotated_url": body_ann_url,
    }


def resolve_local_image_path(img_path: str) -> Path | None:
    """Resolve an existing local image file path for /api/image compatibility."""
    if not img_path:
        return None
    p = Path(img_path)
    if p.exists() and p.is_file():
        return p
    return None
