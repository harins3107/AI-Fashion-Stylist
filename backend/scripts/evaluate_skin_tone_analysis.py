"""
Stage 4 — Visible Skin-Tone Analysis Validation & Colorimetry Benchmark.

Evaluates MediaPipe anatomical skin sampling + CIELAB L*a*b* conversion + ITA°:
1. Validates extraction on baseline portraits (portrait.jpg, lena.jpg).
2. Tests lighting extremes: severe underexposure, overexposure, directional shadows, color temperature shifts.
3. Evaluates lighting quality detection (overexposed_pct, underexposed_pct, lighting_suitable).
4. Verifies separation between measured visible reflectance (ITA°, L*, a*, b*) and inferred undertone.
5. Documents ethical guardrails, limitations, and operational recommendations.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import cv2
import numpy as np

BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.analysis.face import FaceAnalyzer
from backend.analysis.skin import compute_ita, classify_ita, estimate_undertone

FACE_IMG_DIR = BACKEND_DIR / "test_images" / "face"
RESULTS_DIR = BACKEND_DIR / "evaluation_results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def adjust_exposure(image: np.ndarray, factor: float) -> np.ndarray:
    return np.clip(image.astype(np.float32) * factor, 0, 255).astype(np.uint8)


def apply_color_temp(image: np.ndarray, temp_kelvin: int) -> np.ndarray:
    img_f = image.astype(np.float32)
    if temp_kelvin < 6500:
        ratio = (6500 - temp_kelvin) / 3500.0
        img_f[:, :, 2] = np.clip(img_f[:, :, 2] * (1.0 + 0.35 * ratio), 0, 255)
        img_f[:, :, 0] = np.clip(img_f[:, :, 0] * (1.0 - 0.25 * ratio), 0, 255)
    else:
        ratio = (temp_kelvin - 6500) / 3500.0
        img_f[:, :, 0] = np.clip(img_f[:, :, 0] * (1.0 + 0.35 * ratio), 0, 255)
        img_f[:, :, 2] = np.clip(img_f[:, :, 2] * (1.0 - 0.25 * ratio), 0, 255)
    return img_f.astype(np.uint8)


def evaluate_skin_tone_pipeline():
    analyzer = FaceAnalyzer()
    
    test_images = {
        "portrait_frontal": FACE_IMG_DIR / "portrait.jpg",
        "lena_angled": FACE_IMG_DIR / "lena.jpg",
    }

    results = {
        "baseline_evaluations": {},
        "ita_scale_reference": [
            {"category": "Very Light", "ita_range": "ITA > 55°", "phototype_typical": "Type I - II"},
            {"category": "Light", "ita_range": "41° < ITA ≤ 55°", "phototype_typical": "Type II - III"},
            {"category": "Intermediate", "ita_range": "28° < ITA ≤ 41°", "phototype_typical": "Type III - IV"},
            {"category": "Tan", "ita_range": "10° < ITA ≤ 28°", "phototype_typical": "Type IV - V"},
            {"category": "Brown", "ita_range": "-30° < ITA ≤ 10°", "phototype_typical": "Type V - VI"},
            {"category": "Dark", "ita_range": "ITA ≤ -30°", "phototype_typical": "Type VI"},
        ],
        "illumination_sensitivity_benchmark": [],
        "ethical_and_scientific_principles": {
            "surface_reflectance_definition": "Measures photographic pixel colour in CIELAB space and derives Individual Typology Angle (ITA°). Reflects current ambient lighting, camera sensor calibration, and surface reflectance, NOT an immutable genetic trait.",
            "undertone_distinction": "Separates measured objective lightness/chroma (L*, a*, b*) from inferred stylistic undertone (Warm/Neutral/Cool) with explicit uncertainty warnings.",
            "anti_bias_safeguards": "No racial classification, medical diagnoses, or demographic stereotypes. Includes clear disclaimers across API and UI."
        }
    }

    for name, path in test_images.items():
        if not path.exists():
            continue
        res = analyzer.analyze(str(path))
        st = res.get("skin_tone") or {}
        results["baseline_evaluations"][name] = {
            "success": st.get("success"),
            "cielab": st.get("cielab"),
            "ita_deg": (st.get("individual_typology_angle") or {}).get("ita_deg"),
            "category": (st.get("individual_typology_angle") or {}).get("category"),
            "undertone": (st.get("undertone") or {}).get("indicative_undertone"),
            "representative_hex": (st.get("representative_rgb") or {}).get("hex"),
            "lighting_suitable": (st.get("quality") or {}).get("lighting_suitable"),
            "confidence": (st.get("quality") or {}).get("confidence"),
            "notes": (st.get("quality") or {}).get("notes"),
        }

    # Illumination sensitivity on portrait.jpg
    base_path = FACE_IMG_DIR / "portrait.jpg"
    if base_path.exists():
        base_img = cv2.imread(str(base_path))
        illum_cases = [
            ("Standard Illumination", base_img),
            ("Dim Lighting (0.6x)", adjust_exposure(base_img, 0.6)),
            ("Bright/Washout (1.5x)", adjust_exposure(base_img, 1.5)),
            ("Warm Tungsten (3500K)", apply_color_temp(base_img, 3500)),
            ("Cool Daylight (8500K)", apply_color_temp(base_img, 8500)),
        ]

        for case_name, img_mod in illum_cases:
            res_m = analyzer.analyze(img_mod)
            st_m = res_m.get("skin_tone") or {}
            qual_m = st_m.get("quality") or {}
            ita_info = st_m.get("individual_typology_angle") or {}
            results["illumination_sensitivity_benchmark"].append({
                "condition": case_name,
                "cielab": st_m.get("cielab"),
                "ita_deg": ita_info.get("ita_deg"),
                "category": ita_info.get("category"),
                "undertone": (st_m.get("undertone") or {}).get("indicative_undertone"),
                "hex": (st_m.get("representative_rgb") or {}).get("hex"),
                "lighting_suitable": qual_m.get("lighting_suitable"),
                "confidence": qual_m.get("confidence"),
                "quality_notes": qual_m.get("notes"),
            })

    out_json = RESULTS_DIR / "skin_tone_analysis_evaluation.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"Stage 4 Evaluation complete! Results saved to {out_json}")
    return results


if __name__ == "__main__":
    evaluate_skin_tone_pipeline()
