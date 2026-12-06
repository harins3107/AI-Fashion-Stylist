"""
Test suite for the minimal testing UI server.
Starts PersonalAnalysisHandler in a thread, sends real HTTP requests
for sample retrieval, face upload/analysis, body upload/analysis,
and combined personal analysis.
"""

from __future__ import annotations

import base64
import json
import sys
import threading
import time
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from ui import PersonalAnalysisHandler, find_free_port


class TestUIServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.port = find_free_port(5500, 5600)
        cls.base_url = f"http://127.0.0.1:{cls.port}"
        cls.server = ThreadingHTTPServer(("127.0.0.1", cls.port), PersonalAnalysisHandler)
        cls.server_thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.server_thread.start()
        time.sleep(0.5)

        # Read sample face & body images as data URLs
        face_path = BACKEND_ROOT / "test_images" / "face" / "portrait.jpg"
        with open(face_path, "rb") as f:
            b64_face = base64.b64encode(f.read()).decode("ascii")
        cls.face_data_url = f"data:image/jpeg;base64,{b64_face}"

        body_path = BACKEND_ROOT / "test_images" / "body" / "standing_sample.jpg"
        with open(body_path, "rb") as f:
            b64_body = base64.b64encode(f.read()).decode("ascii")
        cls.body_data_url = f"data:image/jpeg;base64,{b64_body}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def test_01_get_home_page(self):
        req = urllib.request.Request(f"{self.base_url}/")
        with urllib.request.urlopen(req) as resp:
            self.assertEqual(resp.status, 200)
            html = resp.read().decode("utf-8")
            self.assertIn("AI Fashion Stylist — Personal Analysis Test UI", html)
            self.assertIn("FACE ANALYSIS", html)
            self.assertIn("BODY ANALYSIS", html)

    def test_02_get_sample_image(self):
        req = urllib.request.Request(f"{self.base_url}/api/sample?name=portrait&kind=face")
        with urllib.request.urlopen(req) as resp:
            self.assertEqual(resp.status, 200)
            data = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(data["ok"])
            self.assertTrue(data["data_url"].startswith("data:image/jpeg;base64,"))

    def test_03_analyze_combined_face_and_body(self):
        payload = json.dumps({
            "face_image": self.face_data_url,
            "body_image": self.body_data_url,
        }).encode("utf-8")

        req = urllib.request.Request(
            f"{self.base_url}/api/analyze",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req) as resp:
            self.assertEqual(resp.status, 200)
            data = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(data["ok"])
            profile = data["profile"]

            # Validate TWO SEPARATE sections
            self.assertIn("face_analysis", profile)
            self.assertIn("body_analysis", profile)
            self.assertTrue(profile["face_analysis"]["face_detected"])
            self.assertTrue(profile["body_analysis"]["person_detected"])
            self.assertIn(profile["face_analysis"]["face_shape"]["category"], ["diamond", "heart", "oval", "round", "square", "oblong"])
            self.assertIn(profile["body_analysis"]["proportion_analysis"]["category"], ["balanced", "shoulder_dominant", "hip_dominant"])

            # Formatted text report presents both sections
            self.assertIn("[SECTION 1] FACE ANALYSIS", data["formatted_text"])
            self.assertIn("[SECTION 2] BODY ANALYSIS", data["formatted_text"])

            # Annotated images exist as data URLs
            self.assertIsNotNone(data["face_annotated_url"])
            self.assertIsNotNone(data["body_annotated_url"])

    def test_04_analyze_face_only(self):
        payload = json.dumps({
            "face_image": self.face_data_url,
            "body_image": None,
        }).encode("utf-8")

        req = urllib.request.Request(
            f"{self.base_url}/api/analyze",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req) as resp:
            self.assertEqual(resp.status, 200)
            data = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(data["ok"])
            profile = data["profile"]

            self.assertTrue(profile["face_analysis"]["face_detected"])
            self.assertIsNone(profile["body_analysis"])

    def test_05_analyze_body_only(self):
        payload = json.dumps({
            "face_image": None,
            "body_image": self.body_data_url,
        }).encode("utf-8")

        req = urllib.request.Request(
            f"{self.base_url}/api/analyze",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req) as resp:
            self.assertEqual(resp.status, 200)
            data = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(data["ok"])
            profile = data["profile"]

            self.assertIsNone(profile["face_analysis"])
            self.assertTrue(profile["body_analysis"]["person_detected"])


    def test_06_analyze_skin_tone(self):
        payload = json.dumps({
            "face_image": self.face_data_url,
        }).encode("utf-8")

        req = urllib.request.Request(
            f"{self.base_url}/api/skin-tone",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req) as resp:
            self.assertEqual(resp.status, 200)
            data = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(data["ok"])
            self.assertIn("skin_tone", data)
            st = data["skin_tone"]
            self.assertTrue(st["success"])
            self.assertIn("cielab", st)
            self.assertIn("individual_typology_angle", st)
            self.assertIn("undertone", st)
            self.assertIn("representative_rgb", st)


if __name__ == "__main__":
    unittest.main(verbosity=2)
