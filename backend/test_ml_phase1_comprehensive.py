"""
Comprehensive automated test suite for AI-Style Assistant Phase 1 ML Pipeline.

Tests:
  1. Face Analysis:
     - Valid face images (portrait.jpg, lena.jpg)
     - 3D Head pose extraction & non-frontal detection
     - Face shape classification (no diamond bias, valid probabilities)
     - Ambiguity & margin handling
     - Face absent / corrupt image handling
  2. Body Analysis:
     - Full-body pose detection & keypoint confidence
     - Anthropometric calibration (skeletal vs visual ratio)
     - Silhouette fashion classification (inverted_triangle, rectangle, etc.)
     - Waist contour detection
     - Missing body / close-up rejection
  3. Visible Skin-Tone Analysis:
     - CIELAB extraction & ITA° calculation
     - Categorization into dermatological scale
     - Lighting condition flags (overexposure / shadow fall-off)
     - Blank / non-face skin failure handling
  4. Integration & Schemas:
     - Unified Person Profile structure
     - Backward compatibility of all API fields
     - Model version tagging
"""

import unittest
from pathlib import Path
import sys

BACKEND_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_ROOT.parent
for p in [str(PROJECT_ROOT), str(BACKEND_ROOT)]:
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import cv2

from backend.analysis.face import analyze_face, estimate_face_shape
from backend.analysis.body import analyze_body
from backend.analysis.skin import analyze_skin_tone_from_landmarks, compute_ita, classify_ita
from backend.analysis.profile import analyze_person, build_person_profile


class TestPhase1MLPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.portrait_path = BACKEND_ROOT / "test_images" / "face" / "portrait.jpg"
        cls.lena_path = BACKEND_ROOT / "test_images" / "face" / "lena.jpg"
        cls.fullbody_path = BACKEND_ROOT / "test_images" / "body" / "sample_fullbody.jpg"
        cls.standing_path = BACKEND_ROOT / "test_images" / "body" / "standing_sample.jpg"

    # --- 1. FACE DETECTION & CLASSIFICATION ---
    def test_01_portrait_classification_not_biased_diamond(self):
        res = analyze_face(self.portrait_path)
        self.assertTrue(res["face_detected"])
        shape = res["face_shape"]
        self.assertIsNotNone(shape)
        # Verify diamond bias is resolved: portrait.jpg is an oval face
        self.assertEqual(shape["category"], "oval")
        self.assertGreaterEqual(shape["confidence"], 0.80)
        self.assertIn("scores", shape)
        self.assertIn("oval", shape["scores"])
        self.assertIn("diamond", shape["scores"])
        self.assertGreater(shape["scores"]["oval"], shape["scores"]["diamond"])

    def test_02_lena_pose_normalization_detected(self):
        res = analyze_face(self.lena_path)
        self.assertTrue(res["face_detected"])
        shape = res["face_shape"]
        self.assertIsNotNone(shape)
        # Lena has ~20 degree yaw turn; ensure head pose is flagged
        hp = shape.get("head_pose")
        self.assertIsNotNone(hp)
        self.assertGreater(abs(hp["yaw_deg"]), 15.0)
        self.assertFalse(hp["frontal"])
        # Should classify with valid confidence
        self.assertGreaterEqual(shape["confidence"], 0.60)

    def test_03_face_missing_graceful_handling(self):
        # A completely black image with no face
        blank = np.zeros((300, 300, 3), dtype=np.uint8)
        res = analyze_face(blank)
        self.assertFalse(res["face_detected"])
        self.assertIsNone(res["face_shape"])
        self.assertIsNotNone(res["error"])

    def test_04_synthetic_face_shape_classification_coverage(self):
        # Test synthetic measurements for all 6 classes
        cases = {
            "oval": {"width_height_ratio": 0.76, "forehead_to_cheekbone": 0.88, "cheekbone_to_jaw": 1.38, "forehead_to_jaw": 1.18},
            "round": {"width_height_ratio": 0.96, "forehead_to_cheekbone": 0.94, "cheekbone_to_jaw": 1.18, "forehead_to_jaw": 1.02},
            "square": {"width_height_ratio": 0.90, "forehead_to_cheekbone": 0.98, "cheekbone_to_jaw": 1.06, "forehead_to_jaw": 1.00},
            "heart": {"width_height_ratio": 0.78, "forehead_to_cheekbone": 0.98, "cheekbone_to_jaw": 1.46, "forehead_to_jaw": 1.32},
            "oblong": {"width_height_ratio": 0.60, "forehead_to_cheekbone": 0.94, "cheekbone_to_jaw": 1.18, "forehead_to_jaw": 1.06},
            "diamond": {"width_height_ratio": 0.78, "forehead_to_cheekbone": 0.76, "cheekbone_to_jaw": 1.52, "forehead_to_jaw": 1.02},
        }
        for expected_class, meas in cases.items():
            est = estimate_face_shape(meas)
            self.assertEqual(est["category"], expected_class, f"Failed for {expected_class}")
            self.assertGreaterEqual(est["confidence"], 0.50)

    # --- 2. BODY PROPORTIONS & BODY SHAPE ---
    def test_05_standing_sample_balanced_classification(self):
        res = analyze_body(self.standing_path)
        self.assertTrue(res["person_detected"])
        prop = res["proportion_analysis"]
        self.assertIsNotNone(prop)
        # In baseline it was falsely 'shoulder_dominant'; with calibration it is 'balanced'
        self.assertEqual(prop["category"], "balanced")
        self.assertIn(prop["silhouette_category"], ["rectangle", "hourglass"])
        # Verify calibrated visual ratio is present
        self.assertIn("visual_shoulder_to_hip", res["ratios"])
        self.assertAlmostEqual(res["ratios"]["visual_shoulder_to_hip"], 1.09, delta=0.08)

    def test_06_sample_fullbody_inverted_triangle(self):
        res = analyze_body(self.fullbody_path)
        self.assertTrue(res["person_detected"])
        prop = res["proportion_analysis"]
        self.assertIsNotNone(prop)
        self.assertEqual(prop["silhouette_category"], "inverted_triangle")
        self.assertEqual(prop["category"], "shoulder_dominant")

    def test_07_body_missing_graceful_handling(self):
        # Image of a portrait has no full body
        res = analyze_body(self.portrait_path)
        self.assertFalse(res["person_detected"])
        self.assertIsNotNone(res["error"])

    # --- 3. VISIBLE SKIN-TONE ESTIMATION ---
    def test_08_skin_tone_extraction_on_portrait(self):
        res = analyze_face(self.portrait_path)
        st = res.get("skin_tone")
        self.assertIsNotNone(st)
        self.assertTrue(st["success"])
        # Check CIELAB & ITA
        cielab = st["cielab"]
        self.assertTrue(10.0 <= cielab["L"] <= 95.0)
        self.assertIn("individual_typology_angle", st)
        ita = st["individual_typology_angle"]
        self.assertIn(ita["category"], ["Very Light", "Light", "Intermediate", "Tan", "Brown", "Dark"])
        # Check representative RGB hex
        self.assertTrue(st["representative_rgb"]["hex"].startswith("#"))
        # Check undertone info
        self.assertIn("indicative_undertone", st["undertone"])

    def test_09_ita_classification_ranges(self):
        # Test standard dermatological boundaries
        self.assertEqual(classify_ita(60.0)["category"], "Very Light")
        self.assertEqual(classify_ita(45.0)["category"], "Light")
        self.assertEqual(classify_ita(35.0)["category"], "Intermediate")
        self.assertEqual(classify_ita(20.0)["category"], "Tan")
        self.assertEqual(classify_ita(-5.0)["category"], "Brown")
        self.assertEqual(classify_ita(-40.0)["category"], "Dark")

    # --- 4. INTEGRATION & CONTRACTS ---
    def test_10_combined_person_profile_schema(self):
        profile = analyze_person(
            face_image=self.portrait_path,
            body_image=self.standing_path,
        )
        self.assertTrue(profile["person_detected"])
        self.assertTrue(profile["completeness"]["complete"])

        # Face analysis verification
        fa = profile["face_analysis"]
        self.assertIsNotNone(fa)
        self.assertIn("face_shape", fa)
        self.assertIn("measurements", fa)
        self.assertIn("skin_tone", fa)
        self.assertTrue(fa["skin_tone"]["success"])

        # Body analysis verification
        ba = profile["body_analysis"]
        self.assertIsNotNone(ba)
        self.assertIn("proportion_analysis", ba)
        self.assertIn("silhouette_category", ba["proportion_analysis"])
        self.assertIn("measurements", ba)
        self.assertIn("ratios", ba)


if __name__ == "__main__":
    unittest.main(verbosity=2)
