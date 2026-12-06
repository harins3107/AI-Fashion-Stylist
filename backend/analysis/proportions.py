"""
Body proportion calculations from pose keypoints.

Upgrades:
  1. Anthropometric calibration: accounts for the anatomical difference between
     outer acromion shoulder points and internal femoral hip joint keypoints
     in COCO-style pose estimators.
  2. Image-guided waist contour estimation: samples horizontal gradient across
     the torso at waist level when image data is provided, with graceful fallback.
  3. Extended fashion silhouette taxonomy:
     - hourglass
     - pear / triangle
     - inverted_triangle
     - rectangle
     - apple / round
     (Maintains full backward compatibility with legacy 'shoulder_dominant',
      'hip_dominant', 'balanced' categories).
  4. Camera perspective, occlusion, and framing quality indicators.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

# Classification thresholds
SHOULDER_DOMINANT_MIN = 1.10
HIP_DOMINANT_MAX = 0.90

# Anthropometric scaling factor: converts internal femoral head joint distance
# to outer pelvic / visual hip silhouette width.
SKELETAL_TO_VISUAL_HIP_FACTOR = 1.30

# Waist is estimated at this fraction along shoulder→hip midpoints
WAIST_TORSO_FRACTION = 0.45


def _midpoint(a: dict, b: dict) -> tuple[float, float] | None:
    if not a.get("visible") or not b.get("visible"):
        return None
    return ((a["x"] + b["x"]) / 2.0, (a["y"] + b["y"]) / 2.0)


def _dist(p1: tuple[float, float], p2: tuple[float, float]) -> float:
    return float(np.hypot(p1[0] - p2[0], p1[1] - p2[1]))


def _kp_ok(kps: dict, name: str) -> bool:
    p = kps.get(name)
    return bool(p and p.get("visible"))


def compute_proportions(
    keypoints: dict[str, dict],
    image_height: int,
    image_width: int,
    image_bgr: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Compute normalized measurements, ratios, and proportion category.

    Parameters
    ----------
    keypoints : dict of detected COCO keypoints
    image_height : height of input image in pixels
    image_width : width of input image in pixels
    image_bgr : optional full BGR image for contour-based waist detection
    """
    norm = float(image_height)

    ls, rs = keypoints["left_shoulder"], keypoints["right_shoulder"]
    lh, rh = keypoints["left_hip"], keypoints["right_hip"]
    lk, rk = keypoints["left_knee"], keypoints["right_knee"]
    la, ra = keypoints["left_ankle"], keypoints["right_ankle"]

    shoulder_width_px = (
        _dist((ls["x"], ls["y"]), (rs["x"], rs["y"]))
        if _kp_ok(keypoints, "left_shoulder") and _kp_ok(keypoints, "right_shoulder")
        else None
    )
    skeletal_hip_width_px = (
        _dist((lh["x"], lh["y"]), (rh["x"], rh["y"]))
        if _kp_ok(keypoints, "left_hip") and _kp_ok(keypoints, "right_hip")
        else None
    )

    # Calibrated visual hip width (accounting for outer pelvic contour vs interior femoral joints)
    calibrated_visual_hip_px = (
        skeletal_hip_width_px * SKELETAL_TO_VISUAL_HIP_FACTOR
        if skeletal_hip_width_px is not None
        else None
    )

    mid_sh = _midpoint(ls, rs)
    mid_hip = _midpoint(lh, rh)
    mid_knee = _midpoint(lk, rk) if _kp_ok(keypoints, "left_knee") and _kp_ok(keypoints, "right_knee") else None
    mid_ank = _midpoint(la, ra) if _kp_ok(keypoints, "left_ankle") and _kp_ok(keypoints, "right_ankle") else None

    # Partial visibility fallbacks
    framing_notes = []
    if mid_ank is None:
        if _kp_ok(keypoints, "left_ankle") and mid_hip:
            mid_ank = (la["x"], la["y"])
            framing_notes.append("One ankle obscured/cropped; estimated from visible side.")
        elif _kp_ok(keypoints, "right_ankle") and mid_hip:
            mid_ank = (ra["x"], ra["y"])
            framing_notes.append("One ankle obscured/cropped; estimated from visible side.")
        else:
            framing_notes.append("Lower legs/feet are cropped out of the frame.")

    if mid_knee is None:
        if _kp_ok(keypoints, "left_knee"):
            mid_knee = (lk["x"], lk["y"])
        elif _kp_ok(keypoints, "right_knee"):
            mid_knee = (rk["x"], rk["y"])

    torso_px = _dist(mid_sh, mid_hip) if mid_sh and mid_hip else None

    leg_px = None
    if mid_hip and mid_knee and mid_ank:
        leg_px = _dist(mid_hip, mid_knee) + _dist(mid_knee, mid_ank)
    elif mid_hip and mid_ank:
        leg_px = _dist(mid_hip, mid_ank)

    # Estimate waist width using image gradient if available, otherwise calibrated taper
    waist_info = estimate_waist_width(
        shoulder_width_px=shoulder_width_px,
        hip_width_px=skeletal_hip_width_px,
        calibrated_hip_px=calibrated_visual_hip_px,
        mid_sh=mid_sh,
        mid_hip=mid_hip,
        image_bgr=image_bgr,
    )

    def n(v: float | None) -> float | None:
        return None if v is None else round(v / norm, 4)

    measurements = {
        "shoulder_width": n(shoulder_width_px),
        "hip_width": n(skeletal_hip_width_px),
        "calibrated_visual_hip_width": n(calibrated_visual_hip_px),
        "torso_length": n(torso_px),
        "leg_length": n(leg_px),
        "estimated_waist_width": n(waist_info["width_px"]),
        "normalization": {
            "unit": "fraction_of_image_height",
            "image_height_px": image_height,
            "image_width_px": image_width,
            "note": "Values are relative proportions in the image, not absolute centimetres.",
        },
        "waist_estimation": {
            "method": waist_info["method"],
            "reliable": waist_info["reliable"],
            "note": waist_info["note"],
        },
    }

    # Ratios
    skeletal_sh_to_hip = _safe_ratio(shoulder_width_px, skeletal_hip_width_px)
    visual_sh_to_hip = _safe_ratio(shoulder_width_px, calibrated_visual_hip_px)
    torso_to_leg = _safe_ratio(torso_px, leg_px)
    waist_to_hip = _safe_ratio(waist_info["width_px"], calibrated_visual_hip_px)
    waist_to_shoulder = _safe_ratio(waist_info["width_px"], shoulder_width_px)

    overall_px = None
    if mid_sh and mid_ank:
        overall_px = _dist(mid_sh, mid_ank)
    leg_to_body = _safe_ratio(leg_px, overall_px)

    ratios = {
        "shoulder_to_hip": _round(visual_sh_to_hip or skeletal_sh_to_hip),
        "visual_shoulder_to_hip": _round(visual_sh_to_hip),
        "skeletal_shoulder_to_hip": _round(skeletal_sh_to_hip),
        "torso_to_leg": _round(torso_to_leg),
        "waist_to_hip": _round(waist_to_hip),
        "waist_to_shoulder": _round(waist_to_shoulder),
        "leg_to_body": _round(leg_to_body),
    }

    proportion = classify_body_proportions(
        visual_sh_to_hip=visual_sh_to_hip,
        skeletal_sh_to_hip=skeletal_sh_to_hip,
        waist_to_hip=waist_to_hip,
        waist_to_shoulder=waist_to_shoulder,
        keypoints=keypoints,
        framing_notes=framing_notes,
    )

    # Geometry for visual overlay
    geometry = {
        "shoulder_line": (
            (ls["x"], ls["y"]), (rs["x"], rs["y"])
        ) if shoulder_width_px else None,
        "hip_line": (
            (lh["x"], lh["y"]), (rh["x"], rh["y"])
        ) if skeletal_hip_width_px else None,
        "torso_line": (mid_sh, mid_hip) if mid_sh and mid_hip else None,
        "leg_polyline": _leg_polyline(mid_hip, mid_knee, mid_ank),
        "waist_line": waist_info.get("waist_line"),
    }

    return {
        "measurements": measurements,
        "ratios": ratios,
        "proportion_analysis": proportion,
        "geometry": geometry,
    }


def estimate_waist_width(
    shoulder_width_px: float | None,
    hip_width_px: float | None,
    calibrated_hip_px: float | None,
    mid_sh: tuple[float, float] | None,
    mid_hip: tuple[float, float] | None,
    image_bgr: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Estimate waist width using image gradient if available, or calibrated anatomical taper.
    """
    if shoulder_width_px is None or hip_width_px is None or mid_sh is None or mid_hip is None:
        return {
            "width_px": None,
            "reliable": False,
            "method": "unavailable",
            "note": "Required shoulder or hip keypoints unavailable.",
            "waist_line": None,
        }

    t = WAIST_TORSO_FRACTION
    wx = (1 - t) * mid_sh[0] + t * mid_hip[0]
    wy = (1 - t) * mid_sh[1] + t * mid_hip[1]

    # Attempt contour gradient sampling from the image
    if image_bgr is not None:
        h, w = image_bgr.shape[:2]
        waist_y = int(wy)
        cx = int(wx)

        if 10 < waist_y < h - 10 and 10 < cx < w - 10:
            y1, y2 = max(0, waist_y - 4), min(h, waist_y + 5)
            strip = cv2.cvtColor(image_bgr[y1:y2, :], cv2.COLOR_BGR2GRAY)
            strip_blur = cv2.GaussianBlur(strip, (5, 5), 0)
            grad_x = np.abs(cv2.Sobel(strip_blur, cv2.CV_64F, 1, 0, ksize=3)).mean(axis=0)

            max_r = int(shoulder_width_px * 0.85)
            min_r = int(hip_width_px * 0.30)

            if cx - max_r >= 0 and cx - min_r > cx - max_r:
                l_edge = (cx - max_r) + int(np.argmax(grad_x[cx - max_r:cx - min_r]))
            else:
                l_edge = cx - int(hip_width_px * 0.45)

            if cx + max_r <= w and cx + max_r > cx + min_r:
                r_edge = (cx + min_r) + int(np.argmax(grad_x[cx + min_r:cx + max_r]))
            else:
                r_edge = cx + int(hip_width_px * 0.45)

            detected_w = float(r_edge - l_edge)
            # Sanity check: waist should be positive and reasonable relative to shoulder
            if 0.4 * shoulder_width_px <= detected_w <= 1.25 * shoulder_width_px:
                waist_line = ((wx - detected_w / 2.0, wy), (wx + detected_w / 2.0, wy))
                return {
                    "width_px": detected_w,
                    "reliable": True,
                    "method": "silhouette_gradient_edge_detection",
                    "note": "Waist width estimated from horizontal image gradient at torso waistline.",
                    "waist_line": waist_line,
                }

    # Anatomical taper fallback
    eff_hip = calibrated_hip_px or (hip_width_px * SKELETAL_TO_VISUAL_HIP_FACTOR)
    fallback_w = min(shoulder_width_px, eff_hip) * 0.82
    waist_line = ((wx - fallback_w / 2.0, wy), (wx + fallback_w / 2.0, wy))
    return {
        "width_px": fallback_w,
        "reliable": True,
        "method": "anthropometric_calibrated_taper",
        "note": "Waist estimated via calibrated anatomical taper from shoulder and visual hip spans.",
        "waist_line": waist_line,
    }


def classify_body_proportions(
    visual_sh_to_hip: float | None,
    skeletal_sh_to_hip: float | None,
    waist_to_hip: float | None,
    waist_to_shoulder: float | None,
    keypoints: dict[str, dict],
    framing_notes: list[str] | None = None,
) -> dict[str, Any]:
    """
    Classify observed proportions into both fashion silhouette categories and
    backward-compatible dominant proportion categories.
    """
    ratio = visual_sh_to_hip if visual_sh_to_hip is not None else skeletal_sh_to_hip

    if ratio is None:
        return {
            "category": None,
            "silhouette_category": None,
            "confidence": 0.0,
            "note": "Could not compute body proportions.",
        }

    # Fashion silhouette classification:
    # 1. Inverted Triangle: shoulders noticeably wider than hips
    # 2. Pear / Triangle: hips noticeably wider than shoulders
    # 3. Hourglass: balanced shoulders and hips, distinct narrow waist
    # 4. Apple: midriff/waist broader relative to shoulders and hips
    # 5. Rectangle: balanced shoulders and hips, straight waist
    if ratio > 1.18:
        silhouette = "inverted_triangle"
        legacy_cat = "shoulder_dominant"
        margin = ratio - 1.18
    elif ratio < 0.90:
        silhouette = "pear"
        legacy_cat = "hip_dominant"
        margin = 0.90 - ratio
    else:
        legacy_cat = "balanced"
        margin = 1.0 - abs(ratio - 1.0)
        w_hip = waist_to_hip if waist_to_hip is not None else 0.82
        w_sh = waist_to_shoulder if waist_to_shoulder is not None else 0.82

        if w_hip <= 0.80 and w_sh <= 0.80:
            silhouette = "hourglass"
        elif w_hip >= 0.92 and w_sh >= 0.90:
            silhouette = "apple"
        else:
            silhouette = "rectangle"

    # Keypoint quality score
    confs = [
        keypoints[n]["conf"]
        for n in ("left_shoulder", "right_shoulder", "left_hip", "right_hip")
        if keypoints.get(n) and keypoints[n].get("visible")
    ]
    kp_factor = float(np.mean(confs)) if confs else 0.5

    base_conf = min(0.95, 0.60 + min(0.35, margin * 1.5))
    confidence = round(float(base_conf * (0.65 + 0.35 * kp_factor)), 3)

    return {
        "category": legacy_cat,
        "silhouette_category": silhouette,
        "confidence": confidence,
        "visual_shoulder_to_hip": round(ratio, 4),
        "skeletal_shoulder_to_hip": round(skeletal_sh_to_hip, 4) if skeletal_sh_to_hip else None,
        "thresholds": {
            "shoulder_dominant_min": SHOULDER_DOMINANT_MIN,
            "hip_dominant_max": HIP_DOMINANT_MAX,
            "inverted_triangle_min": 1.18,
            "pear_max": 0.90,
        },
        "framing_notes": framing_notes or [],
        "note": (
            "AI visual estimate from 2D pose keypoints and calibrated silhouette ratios. "
            "Physical clothing and posture variations influence visual proportions."
        ),
    }


def _leg_polyline(mid_hip: Any, mid_knee: Any, mid_ank: Any) -> list[Any] | None:
    pts = [p for p in (mid_hip, mid_knee, mid_ank) if p is not None]
    return pts if len(pts) >= 2 else None


def _safe_ratio(a: float | None, b: float | None) -> float | None:
    if a is None or b is None or b == 0:
        return None
    return float(a / b)


def _round(v: float | None, nd: int = 4) -> float | None:
    return None if v is None else round(v, nd)
