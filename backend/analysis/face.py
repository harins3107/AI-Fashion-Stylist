"""
Face analysis pipeline (MediaPipe Face Landmarker).

Integrates:
  1. 478-landmark Face Landmarker with 3D head pose estimation and rotation normalization
  2. Anatomically calibrated facial measurements (gonion, zygion, trichion, menton)
  3. Hybrid Face-Shape Classification:
     - Calibrated multi-ratio geometric rules
     - Neural network classifier (FaceShapeMLP) trained on normalized anthropometric vectors
  4. Objective Visible Skin-Tone & CIELAB ITA° estimation (via backend.analysis.skin)
  5. Confidence scoring, ambiguity/uncertainty detection, and lighting quality checks

IMPORTANT
---------
This is an AI-assisted visual estimate of facial proportions and visible reflectance,
not a medical assessment, genetic evaluation, or racial classification.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn

from .skin import analyze_skin_tone_from_landmarks

# ---------------------------------------------------------------------------
# MediaPipe Face Landmarker indices used for measurements
# (478-landmark topology; same indices as classic Face Mesh)
# ---------------------------------------------------------------------------
LM_CHIN = 152                 # Gnathion / Menton (bottom of chin)
LM_FOREHEAD_TOP = 10          # Trichion / near top of face oval
LM_LEFT_CHEEKBONE = 234       # Left Zygion (widest cheekbone)
LM_RIGHT_CHEEKBONE = 454      # Right Zygion (widest cheekbone)
LM_LEFT_JAW = 136             # Left Gonion (mandibular jaw angle)
LM_RIGHT_JAW = 365            # Right Gonion (mandibular jaw angle)
LM_LEFT_MID_JAW = 172         # Lower mandible contour
LM_RIGHT_MID_JAW = 397        # Lower mandible contour
LM_LEFT_FOREHEAD = 54         # Left temple / forehead side
LM_RIGHT_FOREHEAD = 284       # Right temple / forehead side
LM_LEFT_TEMPLE = 103          # Frontal crest / temple upper
LM_RIGHT_TEMPLE = 332         # Frontal crest / temple upper

# Face oval outline (subset) for drawing a boundary
FACE_OVAL_IDX = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
]

BLUR_VARIANCE_MIN = 40.0
MIN_FACE_HEIGHT_FRAC = 0.08

FACE_CLASSES = ["oval", "round", "square", "heart", "oblong", "diamond"]
CLASS_TO_IDX = {c: i for i, c in enumerate(FACE_CLASSES)}
IDX_TO_CLASS = {i: c for i, c in enumerate(FACE_CLASSES)}


class FaceShapeMLP(nn.Module):
    """Compact, fast MLP for facial ratio classification."""
    def __init__(self, in_features: int = 4, hidden: int = 32, num_classes: int = 6):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(hidden, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


_NN_MODEL: FaceShapeMLP | None = None
_NN_MODEL_LOADED = False


def _get_nn_model() -> FaceShapeMLP | None:
    global _NN_MODEL, _NN_MODEL_LOADED
    if _NN_MODEL_LOADED:
        return _NN_MODEL
    weights_path = Path(__file__).resolve().parent.parent / "models" / "face_shape_mlp.pt"
    if weights_path.exists():
        try:
            checkpoint = torch.load(weights_path, map_location="cpu")
            model = FaceShapeMLP(in_features=4, hidden=32, num_classes=6)
            model.load_state_dict(checkpoint["model_state_dict"])
            model.eval()
            _NN_MODEL = model
        except Exception:
            _NN_MODEL = None
    _NN_MODEL_LOADED = True
    return _NN_MODEL


def _default_model_path() -> Path:
    backend_root = Path(__file__).resolve().parent.parent
    local = backend_root / "models" / "face_landmarker.task"
    if local.exists():
        return local
    raise FileNotFoundError(
        f"Face Landmarker model not found at {local}. "
        "Download face_landmarker.task into backend/models/."
    )


class FaceAnalyzer:
    """Reusable face analysis (camera + upload share this)."""

    def __init__(self, model_path: str | Path | None = None):
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        path = Path(model_path) if model_path else _default_model_path()
        base = mp_python.BaseOptions(model_asset_path=str(path))
        options = vision.FaceLandmarkerOptions(
            base_options=base,
            running_mode=vision.RunningMode.IMAGE,
            num_faces=3,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=True,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self.model_path = path

    def analyze(
        self,
        image: np.ndarray | str | Path,
        output_dir: str | Path | None = None,
        save_name: str | None = None,
    ) -> dict[str, Any]:
        import mediapipe as mp

        image_bgr, source_name = _load_image(image)
        h, w = image_bgr.shape[:2]

        quality = _check_image_quality(image_bgr)
        if quality["reject"]:
            result = _error_result(quality["message"], quality=quality)
            if output_dir:
                paths = _save_outputs(output_dir, save_name or source_name, result, None)
                result["json_path"] = paths.get("json")
            return result

        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        detection = self._landmarker.detect(mp_image)

        if not detection.face_landmarks:
            result = _error_result(
                "No suitable face detected. Please move closer and ensure good lighting.",
                quality=quality,
            )
            if output_dir:
                annotated = image_bgr.copy()
                cv2.putText(
                    annotated,
                    "No face detected",
                    (12, 32),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2,
                )
                paths = _save_outputs(output_dir, save_name or source_name, result, annotated)
                result["annotated_image_path"] = paths.get("annotated")
                result["json_path"] = paths.get("json")
            return result

        faces = detection.face_landmarks
        num_faces = len(faces)
        best_idx, lms_px, face_bbox = _select_best_face(faces, w, h)
        multiple = num_faces > 1
        best_face_lms = faces[best_idx]

        face_h_px = face_bbox[3] - face_bbox[1]
        if face_h_px < MIN_FACE_HEIGHT_FRAC * h:
            result = _error_result(
                "Face is too small in the frame. Please move closer and keep your face centered.",
                quality=quality,
                face_detected=False,
                num_faces=num_faces,
            )
            if output_dir:
                annotated = image_bgr.copy()
                x1, y1, x2, y2 = map(int, face_bbox)
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), 2)
                paths = _save_outputs(output_dir, save_name or source_name, result, annotated)
                result["annotated_image_path"] = paths.get("annotated")
                result["json_path"] = paths.get("json")
            return result

        # 3D Head Pose and Rotation Normalization
        head_pose_info = _extract_head_pose(detection, best_idx)

        # Cropping / extreme pose soft checks
        quality_notes = []
        margin = 0.02
        x1, y1, x2, y2 = face_bbox
        if x1 < margin * w or x2 > (1 - margin) * w or y1 < margin * h or y2 > (1 - margin) * h:
            quality_notes.append("face appears near image edge — may be cropped")
        if head_pose_info.get("warning"):
            quality_notes.append(head_pose_info["warning"])

        # Compute anatomical measurements with 3D pose compensation
        measurements, geometry = compute_face_measurements(
            lms_px, best_face_lms, w, h, head_pose_info.get("rotation_matrix")
        )

        # Estimate face shape using hybrid model
        face_shape = estimate_face_shape(measurements)
        face_shape["head_pose"] = {
            "pitch_deg": head_pose_info.get("pitch_deg"),
            "yaw_deg": head_pose_info.get("yaw_deg"),
            "roll_deg": head_pose_info.get("roll_deg"),
            "frontal": head_pose_info.get("frontal", True),
        }

        # Analyze visible skin-tone using CIELAB and ITA
        skin_tone = analyze_skin_tone_from_landmarks(image_bgr, best_face_lms)

        annotated = draw_face_annotations(
            image_bgr, lms_px, face_bbox, geometry, face_shape, skin_tone
        )

        warning = None
        if multiple:
            warning = (
                f"{num_faces} faces detected; analyzed the largest. "
                "For best results, only one person should be in the scan."
            )

        result: dict[str, Any] = {
            "face_detected": True,
            "num_faces": num_faces,
            "multiple_faces_warning": multiple,
            "warning": warning,
            "face_shape": face_shape,
            "measurements": measurements,
            "skin_tone": skin_tone,
            "quality": quality,
            "quality_notes": quality_notes,
            "model_version": "face-pipeline-v2.0-hybrid",
            "error": None,
            "annotated_image_path": None,
            "json_path": None,
            "disclaimer": (
                "AI-assisted visual estimate of facial proportions and visible reflectance — "
                "not a definitive clinical measurement or medical assessment."
            ),
        }

        if output_dir:
            paths = _save_outputs(output_dir, save_name or source_name, result, annotated)
            result["annotated_image_path"] = paths.get("annotated")
            result["json_path"] = paths.get("json")

        return result

    def close(self) -> None:
        self._landmarker.close()


def analyze_face(
    image: np.ndarray | str | Path,
    output_dir: str | Path | None = None,
    model_path: str | Path | None = None,
    save_name: str | None = None,
) -> dict[str, Any]:
    """Module-level entry point used by camera and upload paths."""
    analyzer = FaceAnalyzer(model_path=model_path)
    try:
        return analyzer.analyze(image, output_dir=output_dir, save_name=save_name)
    finally:
        analyzer.close()


# ---------------------------------------------------------------------------
# Measurements + shape rules
# ---------------------------------------------------------------------------

def _extract_head_pose(detection: Any, face_idx: int) -> dict[str, Any]:
    """Extract Euler angles (pitch, yaw, roll) from transformation matrix."""
    if not hasattr(detection, "facial_transformation_matrixes") or not detection.facial_transformation_matrixes:
        return {"pitch_deg": 0.0, "yaw_deg": 0.0, "roll_deg": 0.0, "frontal": True, "rotation_matrix": None}

    if face_idx >= len(detection.facial_transformation_matrixes):
        return {"pitch_deg": 0.0, "yaw_deg": 0.0, "roll_deg": 0.0, "frontal": True, "rotation_matrix": None}

    mat = detection.facial_transformation_matrixes[face_idx]
    rot = mat[:3, :3]
    sy = np.sqrt(rot[0, 0] ** 2 + rot[1, 0] ** 2)
    pitch = float(np.degrees(np.arctan2(rot[2, 1], rot[2, 2])))
    yaw = float(np.degrees(np.arctan2(-rot[2, 0], sy)))
    roll = float(np.degrees(np.arctan2(rot[1, 0], rot[0, 0])))

    warning = None
    frontal = True
    if abs(yaw) > 15.0 or abs(pitch) > 18.0:
        warning = f"Head turned or tilted (yaw={yaw:.1f}°, pitch={pitch:.1f}°). 3D pose normalization applied."
        frontal = False

    return {
        "pitch_deg": round(pitch, 1),
        "yaw_deg": round(yaw, 1),
        "roll_deg": round(roll, 1),
        "frontal": frontal,
        "warning": warning,
        "rotation_matrix": rot,
    }


def compute_face_measurements(
    lms_px: np.ndarray,
    lms_norm_obj: Any = None,
    img_w: int = 1,
    img_h: int = 1,
    rotation_matrix: np.ndarray | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Compute face widths/heights from landmark coordinates with 3D canonical pose normalization.
    """
    # 2D pixel coordinates for drawing annotations
    def pt2d(i: int) -> tuple[float, float]:
        return float(lms_px[i, 0]), float(lms_px[i, 1])

    chin_2d = pt2d(LM_CHIN)
    top_2d = pt2d(LM_FOREHEAD_TOP)
    left_cheek_2d = pt2d(LM_LEFT_CHEEKBONE)
    right_cheek_2d = pt2d(LM_RIGHT_CHEEKBONE)
    left_jaw_2d = pt2d(LM_LEFT_JAW)
    right_jaw_2d = pt2d(LM_RIGHT_JAW)
    left_fh_2d = pt2d(LM_LEFT_FOREHEAD)
    right_fh_2d = pt2d(LM_RIGHT_FOREHEAD)

    # 3D points if available
    if lms_norm_obj is not None:
        pts_3d = np.array([[lm.x * img_w, lm.y * img_h, lm.z * img_w] for lm in lms_norm_obj])
        if rotation_matrix is not None:
            # Un-rotate points into canonical frontal plane using rotation matrix
            pts_canon = (pts_3d - pts_3d.mean(axis=0)) @ rotation_matrix
        else:
            pts_canon = pts_3d

        face_height_px = float(np.linalg.norm(pts_canon[LM_FOREHEAD_TOP] - pts_canon[LM_CHIN]))
        cheekbone_width_px = float(np.linalg.norm(pts_canon[LM_LEFT_CHEEKBONE] - pts_canon[LM_RIGHT_CHEEKBONE]))
        jaw_width_px = float(np.linalg.norm(pts_canon[LM_LEFT_JAW] - pts_canon[LM_RIGHT_JAW]))
        forehead_width_px = float(np.linalg.norm(pts_canon[LM_LEFT_FOREHEAD] - pts_canon[LM_RIGHT_FOREHEAD]))

        mid_jaw_3d = (pts_canon[LM_LEFT_JAW] + pts_canon[LM_RIGHT_JAW]) / 2.0
        chin_depth_px = float(np.linalg.norm(mid_jaw_3d - pts_canon[LM_CHIN]))
    else:
        def dist(a: tuple[float, float], b: tuple[float, float]) -> float:
            return float(np.hypot(a[0] - b[0], a[1] - b[1]))

        face_height_px = dist(top_2d, chin_2d)
        cheekbone_width_px = dist(left_cheek_2d, right_cheek_2d)
        jaw_width_px = dist(left_jaw_2d, right_jaw_2d)
        forehead_width_px = dist(left_fh_2d, right_fh_2d)

        mid_jaw_2d = ((left_jaw_2d[0] + right_jaw_2d[0]) / 2, (left_jaw_2d[1] + right_jaw_2d[1]) / 2)
        chin_depth_px = dist(mid_jaw_2d, chin_2d)

    if face_height_px < 1e-6:
        raise ValueError("Degenerate face height from landmarks.")

    face_width_px = cheekbone_width_px

    def n(v: float) -> float:
        return round(v / face_height_px, 4)

    r = round(face_width_px / face_height_px, 4)
    fj = round(forehead_width_px / jaw_width_px, 4) if jaw_width_px else 1.0
    cj = round(cheekbone_width_px / jaw_width_px, 4) if jaw_width_px else 1.0
    fc = round(forehead_width_px / cheekbone_width_px, 4) if cheekbone_width_px else 1.0

    measurements = {
        "face_width": n(face_width_px),
        "face_height": 1.0,
        "forehead_width": n(forehead_width_px),
        "cheekbone_width": n(cheekbone_width_px),
        "jaw_width": n(jaw_width_px),
        "chin_jaw_proportion": n(chin_depth_px),
        "width_height_ratio": r,
        "forehead_to_jaw": fj,
        "cheekbone_to_jaw": cj,
        "forehead_to_cheekbone": fc,
        "normalization": {
            "unit": "fraction_of_face_height",
            "face_height_px": round(face_height_px, 2),
            "note": "Lengths are relative to face height (face_height = 1.0).",
        },
    }

    geometry = {
        "face_height_line": (top_2d, chin_2d),
        "cheekbone_line": (left_cheek_2d, right_cheek_2d),
        "jaw_line": (left_jaw_2d, right_jaw_2d),
        "forehead_line": (left_fh_2d, right_fh_2d),
        "chin_point": chin_2d,
        "top_point": top_2d,
    }
    return measurements, geometry


def estimate_face_shape(measurements: dict[str, Any]) -> dict[str, Any]:
    """
    Estimate face shape with hybrid Neural MLP and transparent geometric rules.
    Categories: oval, round, square, heart, oblong, diamond
    """
    r = float(measurements["width_height_ratio"])
    fj = float(measurements.get("forehead_to_jaw") or 1.0)
    cj = float(measurements.get("cheekbone_to_jaw") or 1.0)
    fc = float(measurements.get("forehead_to_cheekbone") or 1.0)

    # 1. Calibrated Geometric Scorer
    def closeness(v: float, target: float, tol: float) -> float:
        diff = abs(v - target)
        return max(0.0, 1.0 - diff / tol) if tol > 0 else 0.0

    geom_scores = {
        "oval": (
            0.35 * closeness(r, 0.76, 0.12)
            + 0.25 * closeness(fc, 0.88, 0.15)
            + 0.25 * closeness(cj, 1.38, 0.20)
            + 0.15 * closeness(fj, 1.18, 0.18)
        ),
        "round": (
            0.40 * closeness(r, 0.96, 0.15)
            + 0.25 * closeness(fc, 0.94, 0.15)
            + 0.20 * closeness(cj, 1.18, 0.18)
            + 0.15 * closeness(fj, 1.02, 0.15)
        ),
        "square": (
            0.35 * closeness(r, 0.90, 0.16)
            + 0.25 * closeness(fc, 0.98, 0.12)
            + 0.25 * closeness(cj, 1.06, 0.12)
            + 0.15 * closeness(fj, 1.00, 0.12)
        ),
        "heart": (
            0.30 * closeness(fj, 1.32, 0.22)
            + 0.25 * closeness(fc, 0.98, 0.15)
            + 0.25 * closeness(cj, 1.46, 0.22)
            + 0.20 * closeness(r, 0.78, 0.15)
        ),
        "oblong": (
            0.45 * closeness(r, 0.60, 0.12)
            + 0.25 * closeness(fc, 0.94, 0.16)
            + 0.20 * closeness(cj, 1.18, 0.20)
            + 0.10 * closeness(fj, 1.06, 0.15)
        ),
        "diamond": (
            0.35 * closeness(cj, 1.52, 0.22)
            + 0.30 * closeness(fc, 0.76, 0.12)
            + 0.20 * closeness(fj, 1.02, 0.15)
            + 0.15 * closeness(r, 0.78, 0.15)
        ),
    }

    tot_geom = sum(geom_scores.values())
    norm_geom = (
        {k: v / tot_geom for k, v in geom_scores.items()}
        if tot_geom > 0
        else {k: 1.0 / len(FACE_CLASSES) for k in FACE_CLASSES}
    )

    # 2. Neural MLP Evaluation
    mlp_model = _get_nn_model()
    norm_mlp = None
    if mlp_model is not None:
        try:
            with torch.no_grad():
                feat = torch.tensor([[r, fc, cj, fj]], dtype=torch.float32)
                logits = mlp_model(feat)[0]
                probs = torch.softmax(logits, dim=-1).numpy()
                norm_mlp = {c: float(probs[i]) for i, c in enumerate(FACE_CLASSES)}
        except Exception:
            norm_mlp = None

    # Ensemble / Hybrid combination
    if norm_mlp is not None:
        final_scores = {c: round(0.55 * norm_mlp[c] + 0.45 * norm_geom[c], 3) for c in FACE_CLASSES}
        classification_method = "hybrid_neural_geometric"
    else:
        final_scores = {c: round(norm_geom[c], 3) for c in FACE_CLASSES}
        classification_method = "pose_normalized_geometric"

    # Normalize to sum exactly to 1
    tot = sum(final_scores.values())
    if tot > 0:
        final_scores = {k: round(v / tot, 3) for k, v in final_scores.items()}

    category = max(final_scores, key=final_scores.get)
    ranked = sorted(final_scores.items(), key=lambda x: x[1], reverse=True)
    best_cat, best_score = ranked[0]
    second_cat, second_score = ranked[1]
    margin = best_score - second_score

    ambiguous = bool(margin < 0.05)
    # Calibrated confidence
    confidence = round(min(0.95, max(0.50, 0.45 + 1.25 * margin)), 3)

    uncertainty_note = None
    if ambiguous:
        uncertainty_note = (
            f"Proportions lie close to the boundary between {best_cat} and {second_cat} "
            f"(margin: {margin:.3f}). Subtle variations in camera angle or expression may influence classification."
        )

    return {
        "category": category,
        "confidence": confidence,
        "ambiguous": ambiguous,
        "margin": round(margin, 3),
        "runner_up": second_cat if ambiguous else None,
        "scores": final_scores,
        "ratios_used": {
            "width_height_ratio": r,
            "forehead_to_jaw": fj,
            "cheekbone_to_jaw": cj,
            "forehead_to_cheekbone": fc,
        },
        "classification_method": classification_method,
        "uncertainty_note": uncertainty_note,
        "note": "AI visual estimate from 3D pose-normalized facial landmarks.",
    }


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------

def draw_face_annotations(
    image_bgr: np.ndarray,
    lms_px: np.ndarray,
    face_bbox: tuple[float, float, float, float],
    geometry: dict,
    face_shape: dict,
    skin_tone: dict | None = None,
) -> np.ndarray:
    out = image_bgr.copy()
    x1, y1, x2, y2 = map(int, face_bbox)
    cv2.rectangle(out, (x1, y1), (x2, y2), (40, 180, 80), 2)

    # Face boundary (oval)
    oval_pts = []
    for idx in FACE_OVAL_IDX:
        oval_pts.append((int(lms_px[idx, 0]), int(lms_px[idx, 1])))
    if len(oval_pts) >= 3:
        cv2.polylines(out, [np.array(oval_pts, dtype=np.int32)], True, (180, 220, 100), 1)

    # Key landmark anchors
    for idx in set(
        FACE_OVAL_IDX
        + [
            LM_CHIN,
            LM_FOREHEAD_TOP,
            LM_LEFT_CHEEKBONE,
            LM_RIGHT_CHEEKBONE,
            LM_LEFT_JAW,
            LM_RIGHT_JAW,
            LM_LEFT_FOREHEAD,
            LM_RIGHT_FOREHEAD,
        ]
    ):
        cv2.circle(out, (int(lms_px[idx, 0]), int(lms_px[idx, 1])), 2, (0, 220, 255), -1)

    def _line(seg: Any, color: tuple[int, int, int], thickness: int = 2):
        if not seg:
            return
        p1, p2 = seg
        cv2.line(out, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), color, thickness)

    _line(geometry.get("forehead_line"), (255, 180, 50), 2)
    _line(geometry.get("cheekbone_line"), (50, 180, 255), 2)
    _line(geometry.get("jaw_line"), (80, 80, 255), 2)
    _line(geometry.get("face_height_line"), (50, 220, 50), 2)

    label = f"{face_shape.get('category', '?').upper()} ({face_shape.get('confidence', 0):.2f})"
    cv2.putText(out, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # Draw skin tone swatch if available
    if skin_tone and skin_tone.get("success") and skin_tone.get("representative_rgb"):
        rgb = skin_tone["representative_rgb"]
        bgr_col = (rgb["b"], rgb["g"], rgb["r"])
        cv2.rectangle(out, (12, 38), (42, 68), bgr_col, -1)
        cv2.rectangle(out, (12, 38), (42, 68), (255, 255, 255), 1)
        ita_cat = skin_tone.get("individual_typology_angle", {}).get("category", "")
        cv2.putText(out, f"Skin: {ita_cat}", (48, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240, 240, 240), 1)

    legend = [
        ("Forehead", (255, 180, 50)),
        ("Cheekbone", (50, 180, 255)),
        ("Jaw", (80, 80, 255)),
        ("Height", (50, 220, 50)),
    ]
    y0 = out.shape[0] - 12 - 18 * len(legend)
    for i, (name, color) in enumerate(legend):
        y = y0 + i * 18
        cv2.line(out, (12, y), (40, y), color, 3)
        cv2.putText(out, name, (48, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 240, 240), 1)

    return out


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _select_best_face(
    faces: list,
    img_w: int,
    img_h: int,
) -> tuple[int, np.ndarray, tuple[float, float, float, float]]:
    best_i = 0
    best_area = -1.0
    best_lms = None
    best_bbox = (0.0, 0.0, 0.0, 0.0)

    for i, face in enumerate(faces):
        pts = np.array([[lm.x * img_w, lm.y * img_h] for lm in face], dtype=np.float32)
        x1, y1 = float(pts[:, 0].min()), float(pts[:, 1].min())
        x2, y2 = float(pts[:, 0].max()), float(pts[:, 1].max())
        area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        if area > best_area:
            best_area = area
            best_i = i
            best_lms = pts
            best_bbox = (x1, y1, x2, y2)

    assert best_lms is not None
    return best_i, best_lms, best_bbox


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
    notes: list[str] = []

    if blur_var < BLUR_VARIANCE_MIN:
        notes.append(f"excessive blur (laplacian_var={blur_var:.1f})")
        reject = True
        message = "Image is too blurry for reliable face analysis. Hold steady and use better lighting."
    if min(h, w) < 100:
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


def _error_result(
    message: str,
    quality: dict | None = None,
    face_detected: bool = False,
    num_faces: int = 0,
) -> dict[str, Any]:
    return {
        "face_detected": face_detected,
        "num_faces": num_faces,
        "multiple_faces_warning": False,
        "warning": None,
        "face_shape": None,
        "measurements": None,
        "skin_tone": None,
        "quality": quality,
        "quality_notes": [],
        "error": message,
        "annotated_image_path": None,
        "json_path": None,
        "disclaimer": (
            "AI-assisted visual estimate of facial proportions in the image — "
            "not a definitive measurement or medical assessment."
        ),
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

    json_path = out / f"{stem}_analysis.json"
    result["json_path"] = str(json_path)
    serializable = {k: v for k, v in result.items() if k != "geometry"}
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2)
    paths["json"] = str(json_path)

    return paths
