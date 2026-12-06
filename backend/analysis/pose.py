"""
YOLO Pose extraction.

Uses a pretrained Ultralytics YOLO Pose model (no training).
COCO-17 keypoint order:

  0 nose
  1 left_eye, 2 right_eye
  3 left_ear, 4 right_ear
  5 left_shoulder, 6 right_shoulder
  7 left_elbow, 8 right_elbow
  9 left_wrist, 10 right_wrist
  11 left_hip, 12 right_hip
  13 left_knee, 14 right_knee
  15 left_ankle, 16 right_ankle

Multi-person policy:
  If several people are detected, we keep the highest-confidence
  detection whose keypoints look like a usable full body.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

# Friendly names for the 17 COCO pose keypoints
KEYPOINT_NAMES = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
]

# Minimum keypoint confidence to treat a point as "visible"
DEFAULT_KP_CONF = 0.35

# Skeleton edges for drawing (pairs of keypoint indices)
SKELETON_EDGES = [
    (5, 6),   # shoulders
    (5, 7), (7, 9),   # left arm
    (6, 8), (8, 10),  # right arm
    (5, 11), (6, 12), # torso sides
    (11, 12),         # hips
    (11, 13), (13, 15),  # left leg
    (12, 14), (14, 16),  # right leg
    (0, 5), (0, 6),   # nose to shoulders (rough head/torso link)
]


def _default_model_path() -> Path:
    """Prefer a local models/ copy; otherwise Ultralytics will download."""
    backend_root = Path(__file__).resolve().parent.parent
    local = backend_root / "models" / "yolo11n-pose.pt"
    if local.exists():
        return local
    # Fallbacks: let ultralytics fetch by name
    return Path("yolo11n-pose.pt")


class PoseEstimator:
    """Thin wrapper around Ultralytics YOLO Pose."""

    def __init__(self, model_path: str | Path | None = None):
        from ultralytics import YOLO

        path = Path(model_path) if model_path else _default_model_path()
        self.model = YOLO(str(path))
        self.model_name = path.name

    def detect(
        self,
        image_bgr: np.ndarray,
        conf: float = 0.25,
        kp_conf: float = DEFAULT_KP_CONF,
    ) -> dict[str, Any]:
        """
        Run pose estimation on a BGR image.

        Returns a dict with:
          - person_detected: bool
          - num_people: int
          - multiple_people_warning: bool
          - pose_confidence: float | None  (box confidence of selected person)
          - keypoints: dict name -> {x, y, conf, visible}  (pixel coords)
          - keypoints_array: (17, 3) float array or None
          - bbox: [x1, y1, x2, y2] or None
          - message: str | None  (user-facing error/hint)
        """
        h, w = image_bgr.shape[:2]
        results = self.model.predict(image_bgr, conf=conf, verbose=False)

        if not results:
            return _empty_result("No suitable body detected.")

        result = results[0]
        if result.keypoints is None or result.boxes is None or len(result.boxes) == 0:
            return _empty_result(
                "Full body not visible. "
                "Please step back and make sure your entire body is inside the frame."
            )

        boxes = result.boxes
        kps_xy = result.keypoints.xy.cpu().numpy()       # (N, 17, 2)
        kps_conf = result.keypoints.conf                 # (N, 17) or None
        if kps_conf is None:
            kps_conf_np = np.ones((len(kps_xy), 17), dtype=np.float32)
        else:
            kps_conf_np = kps_conf.cpu().numpy()

        box_confs = boxes.conf.cpu().numpy()
        box_xyxy = boxes.xyxy.cpu().numpy()

        candidates = []
        for i in range(len(box_confs)):
            kp = np.concatenate(
                [kps_xy[i], kps_conf_np[i][:, None]], axis=1
            )  # (17, 3)
            score = float(box_confs[i])
            full_body_ok, quality_notes = _assess_full_body(kp, w, h, kp_conf)
            candidates.append(
                {
                    "index": i,
                    "box_conf": score,
                    "bbox": box_xyxy[i].tolist(),
                    "keypoints": kp,
                    "full_body_ok": full_body_ok,
                    "quality_notes": quality_notes,
                }
            )

        # Prefer full-body candidates; among those, highest box confidence.
        full = [c for c in candidates if c["full_body_ok"]]
        pool = full if full else candidates
        best = max(pool, key=lambda c: c["box_conf"])

        num_people = len(candidates)
        multiple = num_people > 1

        if not best["full_body_ok"]:
            notes = "; ".join(best["quality_notes"]) or "body partially outside frame"
            return {
                "person_detected": False,
                "num_people": num_people,
                "multiple_people_warning": multiple,
                "pose_confidence": best["box_conf"],
                "keypoints": None,
                "keypoints_array": None,
                "bbox": best["bbox"],
                "message": (
                    "Full body not visible. "
                    "Please step back and make sure your entire body is inside the frame. "
                    f"({notes})"
                ),
                "quality_notes": best["quality_notes"],
            }

        kp = best["keypoints"]
        named = {}
        for idx, name in enumerate(KEYPOINT_NAMES):
            x, y, c = float(kp[idx, 0]), float(kp[idx, 1]), float(kp[idx, 2])
            named[name] = {
                "x": x,
                "y": y,
                "conf": c,
                "visible": c >= kp_conf and x > 0 and y > 0,
            }

        message = None
        if multiple:
            message = (
                "Multiple people detected. "
                "Using the highest-confidence suitable person. "
                "For best results, only one person should be in the scan."
            )

        return {
            "person_detected": True,
            "num_people": num_people,
            "multiple_people_warning": multiple,
            "pose_confidence": best["box_conf"],
            "keypoints": named,
            "keypoints_array": kp,
            "bbox": best["bbox"],
            "message": message,
            "quality_notes": best["quality_notes"],
            "image_size": {"width": w, "height": h},
        }


def _empty_result(message: str) -> dict[str, Any]:
    return {
        "person_detected": False,
        "num_people": 0,
        "multiple_people_warning": False,
        "pose_confidence": None,
        "keypoints": None,
        "keypoints_array": None,
        "bbox": None,
        "message": message,
        "quality_notes": [],
    }


def _assess_full_body(
    kp: np.ndarray,
    img_w: int,
    img_h: int,
    kp_conf: float,
) -> tuple[bool, list[str]]:
    """
    Check whether keypoints look like a usable full-body standing pose.

    Required: both shoulders, both hips, and at least one ankle side
    (preferably both ankles / both knees).
    """
    notes: list[str] = []

    def vis(i: int) -> bool:
        return float(kp[i, 2]) >= kp_conf and kp[i, 0] > 0 and kp[i, 1] > 0

    shoulders = vis(5) and vis(6)
    hips = vis(11) and vis(12)
    knees = vis(13) and vis(14)
    ankles = vis(15) and vis(16)

    if not shoulders:
        notes.append("shoulders not clearly visible")
    if not hips:
        notes.append("hips not clearly visible")
    if not ankles:
        notes.append("ankles/feet not clearly visible — step back")
    if not knees:
        notes.append("knees not clearly visible")

    # Person too small in frame → unreliable proportions
    if shoulders and ankles:
        body_h = abs(float(kp[15, 1] + kp[16, 1]) / 2 - float(kp[5, 1] + kp[6, 1]) / 2)
        if body_h < 0.35 * img_h:
            notes.append("person too small in frame — move closer or step back for full body")

    # Extreme crop: keypoint near image edge
    if shoulders and hips and ankles:
        ys = [kp[i, 1] for i in (5, 6, 11, 12, 15, 16) if vis(i)]
        xs = [kp[i, 0] for i in (5, 6, 11, 12, 15, 16) if vis(i)]
        margin = 0.02
        if ys and (min(ys) < margin * img_h or max(ys) > (1 - margin) * img_h):
            notes.append("body appears cropped at top/bottom")
        if xs and (min(xs) < margin * img_w or max(xs) > (1 - margin) * img_w):
            notes.append("body appears cropped at sides")

    # Standing-ish: shoulders above hips above ankles
    if shoulders and hips and ankles:
        mid_sh_y = (kp[5, 1] + kp[6, 1]) / 2
        mid_hip_y = (kp[11, 1] + kp[12, 1]) / 2
        mid_ank_y = (kp[15, 1] + kp[16, 1]) / 2
        if not (mid_sh_y < mid_hip_y < mid_ank_y):
            notes.append("extreme pose — stand upright facing the camera")

    ok = shoulders and hips and ankles
    # Soften: if one ankle missing but both knees OK, still allow with note
    if not ok and shoulders and hips and knees and (vis(15) or vis(16)):
        ok = True
        notes.append("one ankle weakly detected — leg length may be approximate")

    return ok, notes
