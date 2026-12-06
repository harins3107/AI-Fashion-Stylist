"""
Visible skin-tone estimation and colour analysis pipeline.

Computes objective, continuous visible skin colour in the CIELAB colour space
and derives the scientific Individual Typology Angle (ITA°), mapped to
standard dermatological categories (Chardon et al., 1991; Del Bino et al., 2013).

CRITICAL ETHICAL & SCIENTIFIC GUIDELINES:
------------------------------------------
1. This module measures photographic surface reflectance (visible pixel colour)
   under observed illumination.
2. It distinguishes measured visible colour from inferred undertones and subjective
   seasonal palettes.
3. It DOES NOT classify race, ethnicity, medical conditions, or personality traits.
4. If lighting or exposure is unsuitable for reliable measurement, it flags quality
   warnings and provides actionable guidance.
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from .color_recommender import build_curated_palette, get_or_load_ml_model

# ---------------------------------------------------------------------------
# MediaPipe Face Mesh landmark indices for reliable skin patches
# ---------------------------------------------------------------------------

# Forehead region (central and upper brow, avoiding hairline and eyebrows)
FOREHEAD_LMS = [10, 67, 103, 109, 338, 297, 332, 284, 151, 9, 8, 107, 336]

# Inner left cheek (subject's right in mirror view, image left; avoiding beard line)
LEFT_CHEEK_LMS = [116, 117, 118, 101, 100, 187, 205, 207, 214, 212, 138, 135]

# Inner right cheek (subject's left in mirror view, image right)
RIGHT_CHEEK_LMS = [345, 346, 347, 330, 329, 411, 425, 427, 434, 432, 367, 364]

# Excluded facial features (eyes, eyebrows, lips)
LEFT_EYE_LMS = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
RIGHT_EYE_LMS = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
LIPS_LMS = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146]


def compute_ita(L: float, b: float) -> float:
    """
    Calculate Individual Typology Angle (ITA) in degrees:
      ITA = arctan((L* - 50) / b*) * (180 / pi)

    Higher ITA indicates lighter visible skin tone; lower/negative indicates darker.
    """
    if abs(b) < 1e-6:
        return 90.0 if L >= 50.0 else -90.0
    return float(math.atan2(L - 50.0, b) * 180.0 / math.pi)


def classify_ita(ita: float) -> dict[str, str]:
    """
    Map continuous ITA° to standardized dermatological categories.
    Reference: Chardon et al. (1991), Del Bino & Bernerd (2013).
    """
    if ita > 55.0:
        return {
            "category": "Very Light",
            "code": "very_light",
            "description": "Very fair / very light visible tone (ITA > 55°)",
        }
    elif ita > 41.0:
        return {
            "category": "Light",
            "code": "light",
            "description": "Light / fair visible tone (41° < ITA ≤ 55°)",
        }
    elif ita > 28.0:
        return {
            "category": "Intermediate",
            "code": "intermediate",
            "description": "Intermediate / medium visible tone (28° < ITA ≤ 41°)",
        }
    elif ita > 10.0:
        return {
            "category": "Tan",
            "code": "tan",
            "description": "Tan / olive visible tone (10° < ITA ≤ 28°)",
        }
    elif ita > -30.0:
        return {
            "category": "Brown",
            "code": "brown",
            "description": "Brown / deep visible tone (-30° < ITA ≤ 10°)",
        }
    else:
        return {
            "category": "Dark",
            "code": "dark",
            "description": "Dark / very deep visible tone (ITA ≤ -30°)",
        }


def estimate_undertone(a: float, b: float) -> dict[str, Any]:
    """
    Provide an indicative visible warmth observation based on CIELAB a* (red-green)
    and b* (yellow-blue) chromaticity, with appropriate scientific reservations.
    """
    # In dermatological colorimetry, skin hue angle h = arctan(b*/a*)
    hue_rad = math.atan2(b, a)
    hue_deg = float(math.degrees(hue_rad)) % 360.0

    # Yellow-dominant (b* high relative to a*) -> Warm
    # Red/Pink-dominant (a* high relative to b*) -> Cool
    # Balanced -> Neutral
    ratio = b / a if abs(a) > 1e-5 else 1.0
    if ratio > 1.35:
        undertone = "Warm (Golden/Yellow)"
        tone_code = "warm"
    elif ratio < 0.95:
        undertone = "Cool (Rosy/Red)"
        tone_code = "cool"
    else:
        undertone = "Neutral (Balanced)"
        tone_code = "neutral"

    return {
        "indicative_undertone": undertone,
        "undertone_code": tone_code,
        "hue_angle_deg": round(hue_deg, 1),
        "chroma": round(float(math.hypot(a, b)), 2),
        "note": (
            "Visible undertone indicator derived from image chromaticity (a*, b*). "
            "Ambient illumination strongly influences photograph colours and should not "
            "be treated as an immutable physiological diagnosis."
        ),
    }


def analyze_skin_tone_from_landmarks(
    image_bgr: np.ndarray,
    landmarks: Any,
) -> dict[str, Any]:
    """
    Extract visible skin tone from image and MediaPipe face landmarks.

    Parameters
    ----------
    image_bgr : np.ndarray (H, W, 3) in BGR format
    landmarks : List of normalized landmarks (with .x, .y attributes)
    """
    h, w = image_bgr.shape[:2]

    def to_pts(indices: list[int]) -> np.ndarray:
        return np.array([[int(landmarks[i].x * w), int(landmarks[i].y * h)] for i in indices], dtype=np.int32)

    # 1. Build skin candidate mask from facial anatomical regions
    mask = np.zeros((h, w), dtype=np.uint8)

    for poly_indices in [FOREHEAD_LMS, LEFT_CHEEK_LMS, RIGHT_CHEEK_LMS]:
        pts = to_pts(poly_indices)
        if len(pts) >= 3:
            hull = cv2.convexHull(pts)
            cv2.fillConvexPoly(mask, hull, 255)

    # 2. Subtract non-skin regions (eyes and lips)
    for ex_indices in [LEFT_EYE_LMS, RIGHT_EYE_LMS, LIPS_LMS]:
        pts = to_pts(ex_indices)
        if len(pts) >= 3:
            hull = cv2.convexHull(pts)
            cv2.fillConvexPoly(mask, hull, 0)

    total_candidate_pixels = int(np.count_nonzero(mask))
    if total_candidate_pixels < 200:
        return {
            "success": False,
            "error": "Insufficient facial skin area detected for reliable analysis.",
            "pixel_count": total_candidate_pixels,
        }

    # 3. Convert to CIELAB space
    lab_img = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2Lab)
    raw_lab_pixels = lab_img[mask > 0]

    # OpenCV scales: L* in [0, 255] (scaled from 0-100), a* and b* with +128 offset
    L_vals = raw_lab_pixels[:, 0].astype(float) * 100.0 / 255.0
    a_vals = raw_lab_pixels[:, 1].astype(float) - 128.0
    b_vals = raw_lab_pixels[:, 2].astype(float) - 128.0

    # 4. Filter specular reflections (glare) and deep shadows
    # Valid physiological skin reflectance in typical indoor/outdoor portraiture: 18 <= L* <= 94
    valid_mask = (L_vals >= 18.0) & (L_vals <= 93.0)
    L_clean = L_vals[valid_mask]
    a_clean = a_vals[valid_mask]
    b_clean = b_vals[valid_mask]

    usable_pixels = len(L_clean)
    if usable_pixels < 100:
        return {
            "success": False,
            "error": "Skin regions are obscured by severe shadows or specular glare.",
            "pixel_count": usable_pixels,
        }

    # 5. Robust statistical estimation: trimmed median / 10-90 percentile filtering
    p10, p90 = np.percentile(L_clean, [10, 90])
    robust_idx = (L_clean >= p10) & (L_clean <= p90)
    if np.sum(robust_idx) > 20:
        median_L = float(np.median(L_clean[robust_idx]))
        median_a = float(np.median(a_clean[robust_idx]))
        median_b = float(np.median(b_clean[robust_idx]))
    else:
        median_L = float(np.median(L_clean))
        median_a = float(np.median(a_clean))
        median_b = float(np.median(b_clean))

    # 6. Compute Individual Typology Angle (ITA)
    ita_val = compute_ita(median_L, median_b)
    ita_class = classify_ita(ita_val)
    undertone_info = estimate_undertone(median_a, median_b)

    # 7. Compute representative RGB hex code for visualization
    safe_L = int(np.clip(median_L * 255.0 / 100.0, 0, 255))
    safe_a = int(np.clip(median_a + 128.0, 0, 255))
    safe_b = int(np.clip(median_b + 128.0, 0, 255))
    rep_lab_mat = np.uint8([[[safe_L, safe_a, safe_b]]])
    rep_bgr = cv2.cvtColor(rep_lab_mat, cv2.COLOR_Lab2BGR)[0, 0]
    hex_color = f"#{int(rep_bgr[2]):02x}{int(rep_bgr[1]):02x}{int(rep_bgr[0]):02x}"

    # 8. Lighting Quality Checks
    overexposed_pct = float(np.mean(L_vals > 90.0) * 100.0)
    underexposed_pct = float(np.mean(L_vals < 25.0) * 100.0)
    contrast_std = float(np.std(L_clean))

    quality_notes: list[str] = []
    lighting_ok = True
    if overexposed_pct > 15.0:
        quality_notes.append("High specular reflection or harsh direct lighting detected.")
        lighting_ok = False
    if underexposed_pct > 20.0:
        quality_notes.append("Significant shadow fall-off on facial skin regions.")
        lighting_ok = False
    if contrast_std > 16.0:
        quality_notes.append("High lighting variance across face (strong directional light).")

    confidence = round(
        min(
            0.95,
            max(
                0.40,
                0.90
                - (0.01 * overexposed_pct)
                - (0.01 * underexposed_pct)
                - (0.005 * max(0.0, contrast_std - 10.0)),
            ),
        ),
        3,
    )

    # 9. Compute personalized fashion colour palette from actual measurements
    palette_info = build_curated_palette(
        skin_lab=(round(median_L, 2), round(median_a, 2), round(median_b, 2)),
        undertone_code=undertone_info["undertone_code"],
        ita_deg=round(ita_val, 2),
        lighting_suitable=lighting_ok,
        confidence=confidence,
        use_ml_model=True,
        ml_model_instance=get_or_load_ml_model(),
    )

    return {
        "success": True,
        "cielab": {
            "L": round(median_L, 2),
            "a": round(median_a, 2),
            "b": round(median_b, 2),
        },
        "individual_typology_angle": {
            "ita_deg": round(ita_val, 2),
            "category": ita_class["category"],
            "code": ita_class["code"],
            "description": ita_class["description"],
        },
        "undertone": undertone_info,
        "representative_rgb": {
            "hex": hex_color,
            "r": int(rep_bgr[2]),
            "g": int(rep_bgr[1]),
            "b": int(rep_bgr[0]),
        },
        "palette": palette_info,
        "quality": {
            "lighting_suitable": lighting_ok,
            "confidence": confidence,
            "sample_pixel_count": usable_pixels,
            "overexposed_pct": round(overexposed_pct, 1),
            "underexposed_pct": round(underexposed_pct, 1),
            "lighting_std_dev": round(contrast_std, 2),
            "notes": quality_notes,
        },
        "model_version": "cielab-ita-v2.0",
        "disclaimer": (
            "Visible skin-tone estimation represents photographic surface colour "
            "measured under current image lighting conditions using CIELAB and ITA°. "
            "It is not a medical analysis, genetic evaluation, or racial classification."
        ),
    }

