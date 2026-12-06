"""
Body analysis pipeline.

Camera captures and photo uploads both call `analyze_body()` so there is
a single AI path:

  Image → YOLO Pose → Keypoints → Proportions → Classification
       → JSON + annotated image
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .pose import KEYPOINT_NAMES, SKELETON_EDGES, PoseEstimator
from .proportions import compute_proportions

# Blur: variance of Laplacian below this → warn / optionally reject
BLUR_VARIANCE_MIN = 40.0


class BodyAnalyzer:
    """Reusable body analysis (camera + upload share this)."""

    def __init__(self, model_path: str | Path | None = None):
        self.pose = PoseEstimator(model_path=model_path)

    def analyze(
        self,
        image: np.ndarray | str | Path,
        output_dir: str | Path | None = None,
        save_name: str | None = None,
    ) -> dict[str, Any]:
        """
        Analyze a full-body image.

        Parameters
        ----------
        image : BGR ndarray, or path to an image file
        output_dir : if set, save annotated image + JSON here
        save_name : optional stem for output files
        """
        image_bgr, source_name = _load_image(image)
        h, w = image_bgr.shape[:2]

        quality = _check_image_quality(image_bgr)
        if quality["reject"]:
            result = {
                "person_detected": False,
                "pose_confidence": None,
                "measurements": None,
                "ratios": None,
                "proportion_analysis": None,
                "error": quality["message"],
                "quality": quality,
                "annotated_image_path": None,
                "json_path": None,
            }
            if output_dir:
                paths = _save_outputs(output_dir, save_name or source_name, result, None)
                result["json_path"] = paths.get("json")
            return result

        pose = self.pose.detect(image_bgr)

        if not pose["person_detected"]:
            result = {
                "person_detected": False,
                "pose_confidence": pose.get("pose_confidence"),
                "num_people": pose.get("num_people", 0),
                "multiple_people_warning": pose.get("multiple_people_warning", False),
                "measurements": None,
                "ratios": None,
                "proportion_analysis": None,
                "error": pose.get("message"),
                "quality": quality,
                "quality_notes": pose.get("quality_notes", []),
                "annotated_image_path": None,
                "json_path": None,
            }
            # Still draw bbox if we had a partial detection
            annotated = image_bgr.copy()
            if pose.get("bbox"):
                x1, y1, x2, y2 = map(int, pose["bbox"])
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(
                    annotated,
                    "Full body not visible",
                    (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 0, 255),
                    2,
                )
            if output_dir:
                paths = _save_outputs(
                    output_dir, save_name or source_name, result, annotated
                )
                result["annotated_image_path"] = paths.get("annotated")
                result["json_path"] = paths.get("json")
            return result

        props = compute_proportions(pose["keypoints"], h, w, image_bgr=image_bgr)
        annotated = draw_body_annotations(
            image_bgr,
            pose["keypoints_array"],
            pose.get("bbox"),
            props["geometry"],
            props["proportion_analysis"],
        )

        result: dict[str, Any] = {
            "person_detected": True,
            "pose_confidence": round(float(pose["pose_confidence"]), 4),
            "num_people": pose["num_people"],
            "multiple_people_warning": pose["multiple_people_warning"],
            "warning": pose.get("message"),
            "measurements": props["measurements"],
            "ratios": props["ratios"],
            "proportion_analysis": props["proportion_analysis"],
            "quality": quality,
            "quality_notes": pose.get("quality_notes", []),
            "keypoints": {
                name: {
                    "x": round(pose["keypoints"][name]["x"], 2),
                    "y": round(pose["keypoints"][name]["y"], 2),
                    "conf": round(pose["keypoints"][name]["conf"], 4),
                    "visible": pose["keypoints"][name]["visible"],
                }
                for name in KEYPOINT_NAMES
            },
            "annotated_image_path": None,
            "json_path": None,
        }

        if output_dir:
            paths = _save_outputs(
                output_dir, save_name or source_name, result, annotated
            )
            result["annotated_image_path"] = paths.get("annotated")
            result["json_path"] = paths.get("json")

        return result


def analyze_body(
    image: np.ndarray | str | Path,
    output_dir: str | Path | None = None,
    model_path: str | Path | None = None,
    save_name: str | None = None,
) -> dict[str, Any]:
    """Module-level entry point used by camera and upload paths."""
    analyzer = BodyAnalyzer(model_path=model_path)
    return analyzer.analyze(image, output_dir=output_dir, save_name=save_name)


def draw_body_annotations(
    image_bgr: np.ndarray,
    keypoints: np.ndarray,
    bbox: list[float] | None,
    geometry: dict,
    proportion: dict | None,
) -> np.ndarray:
    """Draw bbox, skeleton, keypoints, and measurement lines."""
    out = image_bgr.copy()

    if bbox is not None:
        x1, y1, x2, y2 = map(int, bbox)
        cv2.rectangle(out, (x1, y1), (x2, y2), (40, 180, 80), 2)
        cv2.putText(
            out,
            "person",
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (40, 180, 80),
            2,
        )

    # Skeleton
    for a, b in SKELETON_EDGES:
        if keypoints[a, 2] >= 0.35 and keypoints[b, 2] >= 0.35:
            pa = (int(keypoints[a, 0]), int(keypoints[a, 1]))
            pb = (int(keypoints[b, 0]), int(keypoints[b, 1]))
            cv2.line(out, pa, pb, (200, 200, 80), 2)

    # Keypoints
    for i in range(len(keypoints)):
        if keypoints[i, 2] >= 0.35:
            cv2.circle(
                out,
                (int(keypoints[i, 0]), int(keypoints[i, 1])),
                4,
                (0, 220, 255),
                -1,
            )

    def _line(seg, color, thickness=2):
        if not seg:
            return
        p1, p2 = seg
        cv2.line(
            out,
            (int(p1[0]), int(p1[1])),
            (int(p2[0]), int(p2[1])),
            color,
            thickness,
        )

    # Measurement overlays
    _line(geometry.get("shoulder_line"), (255, 120, 50), 3)  # orange
    _line(geometry.get("hip_line"), (80, 80, 255), 3)        # red-ish
    _line(geometry.get("torso_line"), (50, 220, 50), 2)      # green
    _line(geometry.get("waist_line"), (255, 0, 200), 2)      # magenta (estimate)

    leg = geometry.get("leg_polyline")
    if leg and len(leg) >= 2:
        for i in range(len(leg) - 1):
            cv2.line(
                out,
                (int(leg[i][0]), int(leg[i][1])),
                (int(leg[i + 1][0]), int(leg[i + 1][1])),
                (255, 200, 0),
                2,
            )

    if proportion and (proportion.get("silhouette_category") or proportion.get("category")):
        sil = (proportion.get("silhouette_category") or proportion.get("category", "")).replace("_", " ").title()
        conf = proportion.get("confidence", 0)
        label = f"{sil} ({conf:.2f})"
        cv2.putText(
            out,
            label,
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )

    # Legend
    legend = [
        ("Shoulder", (255, 120, 50)),
        ("Hip", (80, 80, 255)),
        ("Torso", (50, 220, 50)),
        ("Waist est.", (255, 0, 200)),
        ("Leg", (255, 200, 0)),
    ]
    y0 = out.shape[0] - 12 - 18 * len(legend)
    for i, (name, color) in enumerate(legend):
        y = y0 + i * 18
        cv2.line(out, (12, y), (40, y), color, 3)
        cv2.putText(
            out, name, (48, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 240, 240), 1
        )

    return out


def _load_image(image: np.ndarray | str | Path) -> tuple[np.ndarray, str]:
    if isinstance(image, np.ndarray):
        return image, "capture"
    path = Path(image)
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return img, path.stem


def _check_image_quality(image_bgr: np.ndarray) -> dict[str, Any]:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blur_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    h, w = gray.shape
    reject = False
    message = None
    notes = []

    if blur_var < BLUR_VARIANCE_MIN:
        notes.append(f"excessive blur (laplacian_var={blur_var:.1f})")
        reject = True
        message = (
            "Image is too blurry for reliable measurements. "
            "Hold steady and use better lighting."
        )

    if min(h, w) < 120:
        notes.append("image resolution too low")
        reject = True
        message = "Image resolution is too low. Use a clearer photo."

    return {
        "blur_variance": round(blur_var, 2),
        "width": w,
        "height": h,
        "reject": reject,
        "message": message,
        "notes": notes,
    }


def _save_outputs(
    output_dir: str | Path,
    stem: str,
    result: dict[str, Any],
    annotated: np.ndarray | None,
) -> dict[str, str]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}

    if annotated is not None:
        img_path = out / f"{stem}_annotated.jpg"
        cv2.imwrite(str(img_path), annotated)
        paths["annotated"] = str(img_path)
        result["annotated_image_path"] = str(img_path)

    # JSON without huge nested geometry if present; result is already clean
    json_path = out / f"{stem}_analysis.json"
    result["json_path"] = str(json_path)
    serializable = {k: v for k, v in result.items() if k != "geometry"}
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2)
    paths["json"] = str(json_path)

    return paths
