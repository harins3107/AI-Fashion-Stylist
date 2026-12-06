"""
Stage 4 — Camera face scanning.

Flow:
  Open camera → face-position guide + tips → detect suitable face
  → user captures (SPACE) → return BGR image

The returned image is then passed to `analysis.face.analyze_face()`
(same pipeline as photo upload).

Controls:
  SPACE  — capture (preferred when status is READY)
  C      — force capture even if not fully ready (still analyzed)
  ESC/Q  — cancel
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

BACKEND_ROOT = Path(__file__).resolve().parent.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

# Live preview: face should fill a decent portion of the guide
MIN_FACE_FRAC = 0.22          # face height / frame height
MAX_FACE_FRAC = 0.85
CENTER_TOLERANCE = 0.18       # how far face center may drift from guide center
BLUR_MIN = 35.0


@dataclass
class FaceScanResult:
    """Outcome of a camera face-scan session."""

    captured: bool
    image_bgr: np.ndarray | None
    cancelled: bool
    message: str
    live_status: dict[str, Any] | None = None


def _model_path() -> Path:
    backend = Path(__file__).resolve().parent.parent
    path = backend / "models" / "face_landmarker.task"
    if not path.exists():
        raise FileNotFoundError(f"Missing Face Landmarker model: {path}")
    return path


class _LiveFaceChecker:
    """
    Lightweight LIVE face presence check (MediaPipe VIDEO mode).

    Separate from FaceAnalyzer (IMAGE mode) so capture stays independent
    of the full measurement pipeline.
    """

    def __init__(self, model_path: Path | None = None):
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        path = model_path or _model_path()
        options = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(path)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=2,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._timestamp_ms = 0

    def check(self, frame_bgr: np.ndarray) -> dict[str, Any]:
        import mediapipe as mp

        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        self._timestamp_ms += 33  # ~30 FPS clock
        result = self._landmarker.detect_for_video(mp_image, self._timestamp_ms)

        if not result.face_landmarks:
            return {
                "face_visible": False,
                "ready": False,
                "status": "NO_FACE",
                "hint": "No suitable face detected. Move closer and improve lighting.",
                "num_faces": 0,
                "bbox": None,
            }

        # Largest face
        best_bbox = None
        best_area = -1.0
        for face in result.face_landmarks:
            xs = [lm.x * w for lm in face]
            ys = [lm.y * h for lm in face]
            x1, x2 = min(xs), max(xs)
            y1, y2 = min(ys), max(ys)
            area = (x2 - x1) * (y2 - y1)
            if area > best_area:
                best_area = area
                best_bbox = (x1, y1, x2, y2)

        assert best_bbox is not None
        x1, y1, x2, y2 = best_bbox
        face_h = y2 - y1
        face_cx = (x1 + x2) / 2
        face_cy = (y1 + y2) / 2
        frac = face_h / h

        guide_cx, guide_cy = w * 0.5, h * 0.45
        dx = abs(face_cx - guide_cx) / w
        dy = abs(face_cy - guide_cy) / h

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())

        num_faces = len(result.face_landmarks)
        issues = []
        if frac < MIN_FACE_FRAC:
            issues.append("move closer")
        if frac > MAX_FACE_FRAC:
            issues.append("move back a little")
        if dx > CENTER_TOLERANCE or dy > CENTER_TOLERANCE:
            issues.append("center your face in the oval")
        if blur < BLUR_MIN:
            issues.append("hold steady / improve lighting")
        if num_faces > 1:
            issues.append("only one person should be in frame")

        ready = len(issues) == 0
        if ready:
            status, hint = "READY", "Face looks good — press SPACE to capture"
        elif not issues:
            status, hint = "WAIT", "Adjust position"
        else:
            status = "ADJUST"
            hint = "Please: " + "; ".join(issues)

        return {
            "face_visible": True,
            "ready": ready,
            "status": status,
            "hint": hint,
            "num_faces": num_faces,
            "bbox": best_bbox,
            "face_height_frac": round(frac, 3),
            "blur_variance": round(blur, 1),
        }

    def close(self) -> None:
        self._landmarker.close()


def scan_face_from_camera(
    camera_index: int = 0,
    mirror: bool = True,
    window_name: str = "Scan Face — AI Fashion Stylist",
) -> FaceScanResult:
    """
    Open the device camera and guide the user through a face capture.

    Returns a FaceScanResult. On success, `image_bgr` is the captured frame
    (unmirrored, as the sensor saw it — better for consistent analysis).
    """
    # CAP_DSHOW is more reliable on many Windows webcams
    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        return FaceScanResult(
            captured=False,
            image_bgr=None,
            cancelled=True,
            message="Could not open camera. Check permissions and try another --camera index.",
        )

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    checker = _LiveFaceChecker()
    last_status: dict[str, Any] | None = None
    captured_frame: np.ndarray | None = None
    # Analyze every Nth frame to keep UI smooth
    frame_i = 0
    check_every = 2

    tips = [
        "Face the camera",
        "Keep your face relatively straight",
        "Use good / natural lighting",
        "Avoid heavy filters",
    ]

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                return FaceScanResult(
                    captured=False,
                    image_bgr=None,
                    cancelled=True,
                    message="Camera stopped returning frames.",
                )

            # Keep a raw (unmirrored) copy for analysis/capture
            raw = frame.copy()
            display = cv2.flip(raw, 1) if mirror else raw.copy()

            frame_i += 1
            if frame_i % check_every == 0 or last_status is None:
                # Suitability is judged on the display-oriented geometry when mirrored
                check_src = display if mirror else raw
                last_status = checker.check(check_src)

            _draw_face_guide(display, last_status, tips)

            cv2.imshow(window_name, display)
            key = cv2.waitKey(1) & 0xFF

            if key in (27, ord("q"), ord("Q")):  # ESC / Q
                return FaceScanResult(
                    captured=False,
                    image_bgr=None,
                    cancelled=True,
                    message="Face scan cancelled.",
                    live_status=last_status,
                )

            if key == ord(" "):
                if last_status and last_status.get("ready"):
                    captured_frame = raw
                    break
                # SPACE while not ready: gentle nudge, do not capture yet
                if last_status:
                    last_status = {
                        **last_status,
                        "hint": (last_status.get("hint") or "")
                        + "  |  Wait for READY, or press C to force capture",
                    }

            if key in (ord("c"), ord("C")):
                captured_frame = raw
                break

    finally:
        checker.close()
        cap.release()
        cv2.destroyWindow(window_name)
        cv2.waitKey(1)

    if captured_frame is None:
        return FaceScanResult(
            captured=False,
            image_bgr=None,
            cancelled=True,
            message="No frame captured.",
            live_status=last_status,
        )

    ready = bool(last_status and last_status.get("ready"))
    return FaceScanResult(
        captured=True,
        image_bgr=captured_frame,
        cancelled=False,
        message="Face captured." if ready else "Face captured (forced — quality may be lower).",
        live_status=last_status,
    )


def _draw_face_guide(
    frame: np.ndarray,
    status: dict[str, Any] | None,
    tips: list[str],
) -> None:
    """Overlay oval guide, tips, and live suitability status (in-place)."""
    h, w = frame.shape[:2]
    cx, cy = int(w * 0.5), int(h * 0.45)
    axes = (int(w * 0.18), int(h * 0.28))

    ready = bool(status and status.get("ready"))
    face_visible = bool(status and status.get("face_visible"))
    if ready:
        oval_color = (80, 220, 120)
    elif face_visible:
        oval_color = (80, 180, 255)
    else:
        oval_color = (80, 80, 220)

    # Dim outside the oval so the guide reads clearly
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(mask, (cx, cy), axes, 0, 0, 360, 255, -1)
    outside = mask == 0
    frame[outside] = (frame[outside].astype(np.float32) * 0.55).astype(np.uint8)

    cv2.ellipse(frame, (cx, cy), axes, 0, 0, 360, oval_color, 2)

    if status and status.get("bbox"):
        x1, y1, x2, y2 = map(int, status["bbox"])
        cv2.rectangle(frame, (x1, y1), (x2, y2), oval_color, 1)

    cv2.putText(
        frame, "SCAN FACE", (16, 36),
        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2,
    )

    y = 70
    for tip in tips:
        cv2.putText(
            frame, f"- {tip}", (16, y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1,
        )
        y += 22

    banner = (status or {}).get("status", "STARTING")
    hint = (status or {}).get("hint", "Position your face in the oval")
    banner_color = (80, 220, 120) if ready else (80, 180, 255)
    cv2.rectangle(frame, (0, h - 70), (w, h), (20, 20, 20), -1)
    cv2.putText(
        frame, f"Status: {banner}", (16, h - 42),
        cv2.FONT_HERSHEY_SIMPLEX, 0.65, banner_color, 2,
    )
    cv2.putText(
        frame, hint[:90], (16, h - 16),
        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1,
    )
    cv2.putText(
        frame, "SPACE=capture   C=force   ESC=cancel",
        (max(16, w - 360), 28),
        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1,
    )


def smoke_test_face_camera(
    camera_index: int = 0,
    max_frames: int = 30,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """
    Non-interactive check: open camera, run live face checker for a few
    frames, capture one frame, run the SAME analyze_face() pipeline.

    Used to verify Stage 4 wiring without waiting for a keypress.
    """
    from analysis.face import analyze_face

    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        return {"ok": False, "error": "Could not open camera"}

    checker = _LiveFaceChecker()
    last_status = None
    frame = None
    try:
        for _ in range(max_frames):
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            last_status = checker.check(frame)
            if last_status.get("face_visible"):
                break
    finally:
        checker.close()
        cap.release()

    if frame is None:
        return {"ok": False, "error": "No frames from camera", "live_status": last_status}

    out = Path(output_dir) if output_dir else (
        Path(__file__).resolve().parent.parent / "output" / "face"
    )
    analysis = analyze_face(frame, output_dir=out, save_name="smoke_camera_face")
    return {
        "ok": True,
        "live_status": last_status,
        "face_detected": analysis.get("face_detected"),
        "face_shape": analysis.get("face_shape"),
        "error": analysis.get("error"),
        "annotated_image_path": analysis.get("annotated_image_path"),
        "json_path": analysis.get("json_path"),
    }
