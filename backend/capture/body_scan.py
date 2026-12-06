"""
Stage 5 — Camera body scanning.

Flow:
  Open camera → full-body guide + tips → detect suitable full body
  → user captures (SPACE) → return BGR image

The returned image is then passed to `analysis.body.analyze_body()`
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

from analysis.pose import DEFAULT_KP_CONF, SKELETON_EDGES, PoseEstimator

# Live preview thresholds for a usable standing full-body shot
MIN_BODY_FRAC = 0.50          # shoulder→ankle span / frame height
MAX_BODY_FRAC = 0.98
MARGIN_FRAC = 0.04            # keypoints should stay inside this margin
BLUR_MIN = 30.0
ARM_SPREAD_MIN = 0.04         # wrist-to-hip horizontal gap / frame width (soft)


@dataclass
class BodyScanResult:
    """Outcome of a camera body-scan session."""

    captured: bool
    image_bgr: np.ndarray | None
    cancelled: bool
    message: str
    live_status: dict[str, Any] | None = None


class _LiveBodyChecker:
    """
    LIVE full-body suitability check using YOLO Pose.

    Separate from BodyAnalyzer so capture stays independent of the
    full proportion/classification pipeline.
    """

    def __init__(self, model_path: str | Path | None = None):
        self.pose = PoseEstimator(model_path=model_path)

    def check(self, frame_bgr: np.ndarray) -> dict[str, Any]:
        h, w = frame_bgr.shape[:2]
        pose = self.pose.detect(frame_bgr, conf=0.25, kp_conf=DEFAULT_KP_CONF)

        if not pose.get("person_detected") or pose.get("keypoints_array") is None:
            return {
                "body_visible": False,
                "ready": False,
                "status": "NO_BODY",
                "hint": pose.get("message")
                or (
                    "Full body not visible. "
                    "Step back and keep your entire body inside the frame."
                ),
                "num_people": pose.get("num_people", 0),
                "bbox": pose.get("bbox"),
                "keypoints": None,
            }

        kp = pose["keypoints_array"]  # (17, 3)
        named = pose["keypoints"]

        def vis(name: str) -> bool:
            return bool(named[name]["visible"])

        def xy(name: str) -> tuple[float, float]:
            return named[name]["x"], named[name]["y"]

        issues: list[str] = []

        # Required landmarks for full body
        if not (vis("left_shoulder") and vis("right_shoulder")):
            issues.append("shoulders not clear")
        if not (vis("left_hip") and vis("right_hip")):
            issues.append("hips not clear")
        ankles_ok = vis("left_ankle") and vis("right_ankle")
        if not ankles_ok:
            issues.append("keep feet/ankles in frame — step back")

        # Body height span
        mid_sh_y = (named["left_shoulder"]["y"] + named["right_shoulder"]["y"]) / 2
        if ankles_ok:
            mid_ank_y = (named["left_ankle"]["y"] + named["right_ankle"]["y"]) / 2
        elif vis("left_ankle") or vis("right_ankle"):
            mid_ank_y = (
                named["left_ankle"]["y"]
                if vis("left_ankle")
                else named["right_ankle"]["y"]
            )
        else:
            mid_ank_y = None

        body_frac = None
        if mid_ank_y is not None:
            body_frac = abs(mid_ank_y - mid_sh_y) / h
            if body_frac < MIN_BODY_FRAC:
                issues.append("step closer or fill more of the frame")
            if body_frac > MAX_BODY_FRAC:
                issues.append("step back — body too tight in frame")

        # Standing upright: shoulders above hips above ankles
        if vis("left_hip") and vis("right_hip") and mid_ank_y is not None:
            mid_hip_y = (named["left_hip"]["y"] + named["right_hip"]["y"]) / 2
            if not (mid_sh_y < mid_hip_y < mid_ank_y):
                issues.append("stand straight / upright")

        # Keep body inside frame margins
        key_names = [
            "nose",
            "left_shoulder",
            "right_shoulder",
            "left_hip",
            "right_hip",
            "left_ankle",
            "right_ankle",
        ]
        xs, ys = [], []
        for n in key_names:
            if vis(n):
                x, y = xy(n)
                xs.append(x)
                ys.append(y)
        if xs and ys:
            if min(xs) < MARGIN_FRAC * w or max(xs) > (1 - MARGIN_FRAC) * w:
                issues.append("move sideways — body near frame edge")
            if min(ys) < MARGIN_FRAC * h or max(ys) > (1 - MARGIN_FRAC) * h:
                issues.append("keep head and feet fully inside the frame")

        # Soft tip: arms slightly away from torso
        arm_ok = True
        if vis("left_wrist") and vis("left_hip"):
            if abs(named["left_wrist"]["x"] - named["left_hip"]["x"]) / w < ARM_SPREAD_MIN:
                arm_ok = False
        if vis("right_wrist") and vis("right_hip"):
            if abs(named["right_wrist"]["x"] - named["right_hip"]["x"]) / w < ARM_SPREAD_MIN:
                arm_ok = False
        if not arm_ok:
            issues.append("hold arms slightly away from your body")

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        if blur < BLUR_MIN:
            issues.append("hold steady / improve lighting")

        num_people = int(pose.get("num_people") or 0)
        if num_people > 1:
            issues.append("only one person should be in frame")

        # Also surface pose quality notes (without duplicating)
        for note in pose.get("quality_notes") or []:
            low = note.lower()
            if "crop" in low and "frame edge" not in " ".join(issues):
                issues.append("body may be cropped")

        ready = len(issues) == 0
        if ready:
            status, hint = "READY", "Full body looks good — press SPACE to capture"
        else:
            status = "ADJUST"
            hint = "Please: " + "; ".join(issues[:3])

        return {
            "body_visible": True,
            "ready": ready,
            "status": status,
            "hint": hint,
            "num_people": num_people,
            "bbox": pose.get("bbox"),
            "keypoints": kp,
            "body_height_frac": round(body_frac, 3) if body_frac is not None else None,
            "blur_variance": round(blur, 1),
            "pose_confidence": pose.get("pose_confidence"),
        }


def scan_body_from_camera(
    camera_index: int = 0,
    mirror: bool = True,
    window_name: str = "Scan Body — AI Fashion Stylist",
) -> BodyScanResult:
    """
    Open the device camera and guide the user through a full-body capture.

    Returns a BodyScanResult. On success, `image_bgr` is the captured frame
    (unmirrored) for the shared analyze_body() pipeline.
    """
    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        return BodyScanResult(
            captured=False,
            image_bgr=None,
            cancelled=True,
            message="Could not open camera. Check permissions and try another --camera index.",
        )

    # Prefer a taller preview when the camera supports it
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    checker = _LiveBodyChecker()
    last_status: dict[str, Any] | None = None
    captured_frame: np.ndarray | None = None
    frame_i = 0
    # YOLO is heavier than face landmarks — check less often for smoother UI
    check_every = 4

    tips = [
        "Stand straight",
        "Keep your entire body inside the frame",
        "Keep arms slightly away from your body",
        "Use good lighting",
        "Avoid heavy clothing that hides your outline",
    ]

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                return BodyScanResult(
                    captured=False,
                    image_bgr=None,
                    cancelled=True,
                    message="Camera stopped returning frames.",
                )

            raw = frame.copy()
            display = cv2.flip(raw, 1) if mirror else raw.copy()

            frame_i += 1
            if frame_i % check_every == 0 or last_status is None:
                check_src = display if mirror else raw
                last_status = checker.check(check_src)

            _draw_body_guide(display, last_status, tips)
            cv2.imshow(window_name, display)
            key = cv2.waitKey(1) & 0xFF

            if key in (27, ord("q"), ord("Q")):
                return BodyScanResult(
                    captured=False,
                    image_bgr=None,
                    cancelled=True,
                    message="Body scan cancelled.",
                    live_status=last_status,
                )

            if key == ord(" "):
                if last_status and last_status.get("ready"):
                    captured_frame = raw
                    break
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
        cap.release()
        cv2.destroyWindow(window_name)
        cv2.waitKey(1)

    if captured_frame is None:
        return BodyScanResult(
            captured=False,
            image_bgr=None,
            cancelled=True,
            message="No frame captured.",
            live_status=last_status,
        )

    ready = bool(last_status and last_status.get("ready"))
    return BodyScanResult(
        captured=True,
        image_bgr=captured_frame,
        cancelled=False,
        message="Body captured." if ready else "Body captured (forced — quality may be lower).",
        live_status=last_status,
    )


def _draw_body_guide(
    frame: np.ndarray,
    status: dict[str, Any] | None,
    tips: list[str],
) -> None:
    """Overlay full-body silhouette guide, tips, skeleton, and status."""
    h, w = frame.shape[:2]

    ready = bool(status and status.get("ready"))
    body_visible = bool(status and status.get("body_visible"))
    if ready:
        guide_color = (80, 220, 120)
    elif body_visible:
        guide_color = (80, 180, 255)
    else:
        guide_color = (80, 80, 220)

    # Full-body guide rectangle (standing silhouette zone)
    x1 = int(w * 0.28)
    x2 = int(w * 0.72)
    y1 = int(h * 0.05)
    y2 = int(h * 0.95)
    cv2.rectangle(frame, (x1, y1), (x2, y2), guide_color, 2)

    # Simple head + torso + legs stick figure outline inside the guide
    mid_x = (x1 + x2) // 2
    head_r = int((x2 - x1) * 0.08)
    head_c = (mid_x, y1 + int((y2 - y1) * 0.10))
    cv2.circle(frame, head_c, head_r, guide_color, 1)
    shoulder_y = y1 + int((y2 - y1) * 0.22)
    hip_y = y1 + int((y2 - y1) * 0.48)
    foot_y = y2 - 8
    shoulder_span = int((x2 - x1) * 0.28)
    hip_span = int((x2 - x1) * 0.22)
    cv2.line(frame, (mid_x - shoulder_span, shoulder_y), (mid_x + shoulder_span, shoulder_y), guide_color, 1)
    cv2.line(frame, (mid_x, head_c[1] + head_r), (mid_x, hip_y), guide_color, 1)
    cv2.line(frame, (mid_x - hip_span, hip_y), (mid_x + hip_span, hip_y), guide_color, 1)
    cv2.line(frame, (mid_x - hip_span, hip_y), (mid_x - hip_span - 10, foot_y), guide_color, 1)
    cv2.line(frame, (mid_x + hip_span, hip_y), (mid_x + hip_span + 10, foot_y), guide_color, 1)
    # Arms slightly out
    cv2.line(frame, (mid_x - shoulder_span, shoulder_y), (mid_x - shoulder_span - 25, hip_y - 20), guide_color, 1)
    cv2.line(frame, (mid_x + shoulder_span, shoulder_y), (mid_x + shoulder_span + 25, hip_y - 20), guide_color, 1)

    # Live bbox + skeleton
    if status and status.get("bbox"):
        bx1, by1, bx2, by2 = map(int, status["bbox"])
        cv2.rectangle(frame, (bx1, by1), (bx2, by2), guide_color, 1)

    kp = status.get("keypoints") if status else None
    if kp is not None:
        for a, b in SKELETON_EDGES:
            if kp[a, 2] >= DEFAULT_KP_CONF and kp[b, 2] >= DEFAULT_KP_CONF:
                pa = (int(kp[a, 0]), int(kp[a, 1]))
                pb = (int(kp[b, 0]), int(kp[b, 1]))
                cv2.line(frame, pa, pb, (200, 200, 80), 2)
        for i in range(len(kp)):
            if kp[i, 2] >= DEFAULT_KP_CONF:
                cv2.circle(frame, (int(kp[i, 0]), int(kp[i, 1])), 3, (0, 220, 255), -1)

    cv2.putText(
        frame, "SCAN BODY", (16, 36),
        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2,
    )

    y = 70
    for tip in tips:
        cv2.putText(
            frame, f"- {tip}", (16, y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 220, 220), 1,
        )
        y += 20

    banner = (status or {}).get("status", "STARTING")
    hint = (status or {}).get("hint", "Stand inside the guide outline")
    banner_color = (80, 220, 120) if ready else (80, 180, 255)
    cv2.rectangle(frame, (0, h - 70), (w, h), (20, 20, 20), -1)
    cv2.putText(
        frame, f"Status: {banner}", (16, h - 42),
        cv2.FONT_HERSHEY_SIMPLEX, 0.65, banner_color, 2,
    )
    cv2.putText(
        frame, hint[:95], (16, h - 16),
        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (230, 230, 230), 1,
    )
    cv2.putText(
        frame, "SPACE=capture   C=force   ESC=cancel",
        (max(16, w - 360), 28),
        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1,
    )


def smoke_test_body_camera(
    camera_index: int = 0,
    max_frames: int = 40,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """
    Non-interactive check: open camera, run live body checker, capture one
    frame, run the SAME analyze_body() pipeline.
    """
    from analysis.body import analyze_body

    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        return {"ok": False, "error": "Could not open camera"}

    checker = _LiveBodyChecker()
    last_status = None
    frame = None
    try:
        for _ in range(max_frames):
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            last_status = checker.check(frame)
            # Prefer a frame where at least a person is seen; don't require READY
            # (user may be sitting at a desk during automated smoke tests).
            if last_status.get("body_visible") or last_status.get("bbox"):
                break
    finally:
        cap.release()

    if frame is None:
        return {"ok": False, "error": "No frames from camera", "live_status": last_status}

    out = Path(output_dir) if output_dir else (
        Path(__file__).resolve().parent.parent / "output" / "body"
    )
    analysis = analyze_body(frame, output_dir=out, save_name="smoke_camera_body")
    return {
        "ok": True,
        "live_status": {
            k: v for k, v in (last_status or {}).items() if k != "keypoints"
        },
        "person_detected": analysis.get("person_detected"),
        "proportion_analysis": analysis.get("proportion_analysis"),
        "error": analysis.get("error"),
        "annotated_image_path": analysis.get("annotated_image_path"),
        "json_path": analysis.get("json_path"),
    }
