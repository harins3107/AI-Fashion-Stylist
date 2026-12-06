"""
Automated tests for Person Scanning + Personal Analysis pipeline.
Validates Face Analysis, Body Analysis, Personal Analysis (combined profile),
and error handling.
"""

from __future__ import annotations

import sys
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

import unittest
from analysis.face import analyze_face
from analysis.body import analyze_body
from analysis.profile import (
    analyze_person,
    build_person_profile,
    format_person_profile,
)
from capture.upload import validate_image_file


class TestFashionStylistPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.face_image = BACKEND_ROOT / "test_images" / "face" / "portrait.jpg"
        cls.body_image = BACKEND_ROOT / "test_images" / "body" / "standing_sample.jpg"
        cls.output_dir = BACKEND_ROOT / "output" / "test_run"
        cls.output_dir.mkdir(parents=True, exist_ok=True)

    def test_01_face_analysis_success(self):
        result = analyze_face(
            self.face_image,
            output_dir=self.output_dir / "face",
            save_name="test_face",
        )
        self.assertTrue(result["face_detected"])
        self.assertIsNotNone(result["face_shape"])
        self.assertIn("category", result["face_shape"])
        self.assertIn("confidence", result["face_shape"])
        self.assertIsNotNone(result["measurements"])
        self.assertEqual(result["measurements"]["face_height"], 1.0)
        self.assertIsNotNone(result["annotated_image_path"])
        self.assertIsNotNone(result["json_path"])
        self.assertTrue(Path(result["annotated_image_path"]).exists())
        self.assertTrue(Path(result["json_path"]).exists())

    def test_02_body_analysis_success(self):
        result = analyze_body(
            self.body_image,
            output_dir=self.output_dir / "body",
            save_name="test_body",
        )
        self.assertTrue(result["person_detected"])
        self.assertIsNotNone(result["pose_confidence"])
        self.assertIsNotNone(result["proportion_analysis"])
        self.assertIn("category", result["proportion_analysis"])
        self.assertIn("confidence", result["proportion_analysis"])
        self.assertIsNotNone(result["measurements"])
        self.assertIn("shoulder_width", result["measurements"])
        self.assertIn("hip_width", result["measurements"])
        self.assertIsNotNone(result["ratios"])
        self.assertIsNotNone(result["annotated_image_path"])
        self.assertIsNotNone(result["json_path"])
        self.assertTrue(Path(result["annotated_image_path"]).exists())
        self.assertTrue(Path(result["json_path"]).exists())

    def test_03_personal_analysis_complete(self):
        profile = analyze_person(
            face_image=self.face_image,
            body_image=self.body_image,
            output_dir=self.output_dir / "personal",
            save_name="test_personal_complete",
        )
        self.assertTrue(profile["person_detected"])
        self.assertTrue(profile["completeness"]["has_face"])
        self.assertTrue(profile["completeness"]["has_body"])
        self.assertTrue(profile["completeness"]["complete"])

        # CRITICAL REQUIREMENT: Face and Body Analysis must be TWO SEPARATE sections
        self.assertIn("face_analysis", profile)
        self.assertIn("body_analysis", profile)
        self.assertIsInstance(profile["face_analysis"], dict)
        self.assertIsInstance(profile["body_analysis"], dict)
        self.assertTrue(profile["face_analysis"]["face_detected"])
        self.assertTrue(profile["body_analysis"]["person_detected"])

        # Face analysis has its own data
        self.assertIn("face_shape", profile["face_analysis"])
        self.assertIn("measurements", profile["face_analysis"])

        # Body analysis has its own data
        self.assertIn("proportion_analysis", profile["body_analysis"])
        self.assertIn("measurements", profile["body_analysis"])
        self.assertIn("ratios", profile["body_analysis"])

        # Formatting screen output must present both sections clearly
        screen_output = format_person_profile(profile)
        self.assertIn("[SECTION 1] FACE ANALYSIS", screen_output)
        self.assertIn("[SECTION 2] BODY ANALYSIS", screen_output)
        self.assertIn("Face Shape", screen_output)
        self.assertIn("Proportions", screen_output)

        # JSON profile file exists
        self.assertIsNotNone(profile.get("profile_json_path"))
        self.assertTrue(Path(profile["profile_json_path"]).exists())

    def test_04_personal_analysis_face_only(self):
        profile = analyze_person(
            face_image=self.face_image,
            body_image=None,
            output_dir=self.output_dir / "personal_face_only",
            save_name="test_face_only",
        )
        self.assertTrue(profile["person_detected"])
        self.assertTrue(profile["completeness"]["has_face"])
        self.assertFalse(profile["completeness"]["has_body"])
        self.assertFalse(profile["completeness"]["complete"])
        self.assertIsNotNone(profile["face_analysis"])
        self.assertIsNone(profile["body_analysis"])

        screen_output = format_person_profile(profile)
        self.assertIn("[SECTION 1] FACE ANALYSIS", screen_output)
        self.assertIn("[SECTION 2] BODY ANALYSIS", screen_output)
        self.assertIn("no full body image supplied", screen_output)

    def test_05_personal_analysis_body_only(self):
        profile = analyze_person(
            face_image=None,
            body_image=self.body_image,
            output_dir=self.output_dir / "personal_body_only",
            save_name="test_body_only",
        )
        self.assertTrue(profile["person_detected"])
        self.assertFalse(profile["completeness"]["has_face"])
        self.assertTrue(profile["completeness"]["has_body"])
        self.assertFalse(profile["completeness"]["complete"])
        self.assertIsNone(profile["face_analysis"])
        self.assertIsNotNone(profile["body_analysis"])

        screen_output = format_person_profile(profile)
        self.assertIn("[SECTION 1] FACE ANALYSIS", screen_output)
        self.assertIn("[SECTION 2] BODY ANALYSIS", screen_output)
        self.assertIn("no face image supplied", screen_output)

    def test_06_upload_validation(self):
        valid = validate_image_file(self.face_image, kind="face")
        self.assertTrue(valid.ok)
        self.assertIsNotNone(valid.image_bgr)

        invalid = validate_image_file(BACKEND_ROOT / "main.py", kind="face")
        self.assertFalse(invalid.ok)
        self.assertIsNone(invalid.image_bgr)

    def test_07_face_analysis_graceful_failure(self):
        # A full body image where face is far away / too small
        result = analyze_face(self.body_image)
        self.assertFalse(result["face_detected"])
        self.assertIsNotNone(result["error"])

    def test_08_body_analysis_graceful_failure(self):
        # A close-up face image where full body is not visible
        result = analyze_body(self.face_image)
        self.assertFalse(result["person_detected"])
        self.assertIsNotNone(result["error"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
