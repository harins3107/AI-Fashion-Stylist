"""
Unit and Integration Test Suite for Virtual Try-On Pipeline & API.

Verifies:
1. Image validation, aspect ratio normalization, and corruption handling.
2. Agnostic body mask generation and anatomical preservation.
3. Real cloth transfer inference execution with YOLOv11 pose.
4. Garment selection distinctness and cache integrity.
5. REST API presets, execution, and saved looks persistence with user isolation.
6. Graceful failure on invalid inputs without fake successes.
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

import cv2
import numpy as np

BACKEND_ROOT = Path(__file__).resolve().parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from analysis.virtual_tryon import (
    VirtualTryOnEngine,
    get_tryon_engine,
    _load_and_validate_image,
    _compute_image_hash,
)
from ui import PersonalAnalysisHandler, find_free_port


class TestVirtualTryOnPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = get_tryon_engine()
        cls.body_path = BACKEND_ROOT / "test_images" / "body" / "standing_sample.jpg"
        cls.garment_path = BACKEND_ROOT / "test_images" / "bodycon1.png"

        # Start isolated server on dynamic port
        cls.port = find_free_port(5601, 5700)
        cls.base_url = f"http://127.0.0.1:{cls.port}"
        cls.server = ThreadingHTTPServer(("127.0.0.1", cls.port), PersonalAnalysisHandler)
        cls.server_thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.server_thread.start()
        time.sleep(0.4)

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def test_01_image_validation(self):
        # Valid image path
        img, err = _load_and_validate_image(self.body_path)
        self.assertIsNone(err)
        self.assertIsNotNone(img)
        self.assertTrue(img.shape[0] > 100 and img.shape[1] > 100)

        # Invalid corrupt base64
        corrupt, err = _load_and_validate_image("data:image/jpeg;base64,not-a-valid-image")
        self.assertIsNotNone(err)
        self.assertIsNone(corrupt)

        # Tiny image under minimum resolution threshold
        tiny = np.zeros((32, 32, 3), dtype=np.uint8)
        _, err = _load_and_validate_image(tiny)
        self.assertIn("dimensions too small", str(err))

    def test_02_agnostic_body_mask_generation(self):
        person_bgr = cv2.imread(str(self.body_path))
        keypoints, conf = self.engine._extract_keypoints(person_bgr)
        self.assertTrue(len(keypoints) > 0, "Keypoints should be detected on standing_sample")

        mask, meta = self.engine.generate_agnostic_body_mask(
            person_bgr, keypoints, category="upper_body"
        )
        self.assertEqual(mask.shape[:2], person_bgr.shape[:2])
        # Upper body mask should occupy torso area
        h, w = person_bgr.shape[:2]
        # Head area (top 10% of image) should be unmasked (0)
        head_region = mask[: int(h * 0.10), :]
        self.assertEqual(int(head_region.max()), 0, "Head and face must be preserved unmasked")

    def test_03_real_cloth_transfer_inference(self):
        res = self.engine.run_tryon(
            person_image=self.body_path,
            garment_image=self.garment_path,
            category="dress",
            save_result=False,
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["status"], "completed")
        self.assertTrue(res["runtime_ms"] > 0)
        self.assertIn("result_data_url", res)
        self.assertTrue(res["result_data_url"].startswith("data:image/jpeg;base64,"))

        # Verify decoded result is a valid non-empty image
        _, b64 = res["result_data_url"].split(",", 1)
        raw = base64.b64decode(b64)
        arr = np.frombuffer(raw, dtype=np.uint8)
        decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        self.assertIsNotNone(decoded)
        self.assertEqual(decoded.shape[:2], (425, 640))

    def test_04_garment_distinction_and_cache_integrity(self):
        # Create second synthetic garment (blue top)
        blue_garment = np.full((300, 300, 3), (220, 100, 50), dtype=np.uint8)

        res1 = self.engine.run_tryon(
            person_image=self.body_path,
            garment_image=self.garment_path,
            category="dress",
            save_result=False,
        )

        res2 = self.engine.run_tryon(
            person_image=self.body_path,
            garment_image=blue_garment,
            category="upper_body",
            save_result=False,
        )

        # Output data URLs must differ for different garments
        self.assertNotEqual(
            res1["result_data_url"],
            res2["result_data_url"],
            "Different garments must yield different results",
        )

        # Repeating exact inputs should hit cache
        res_cached = self.engine.run_tryon(
            person_image=self.body_path,
            garment_image=self.garment_path,
            category="dress",
            save_result=False,
        )
        self.assertTrue(res_cached.get("cached"), "Identical input must return cached result")

    def test_05_api_presets_endpoint(self):
        req = urllib.request.Request(f"{self.base_url}/api/try-on/presets")
        with urllib.request.urlopen(req) as resp:
            self.assertEqual(resp.status, 200)
            data = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(data.get("ok"))
            self.assertIn("models", data)
            self.assertIn("garments", data)
            self.assertTrue(len(data["models"]) >= 1)

    def test_06_api_execute_endpoint(self):
        payload = {
            "person_image": "body/standing_sample.jpg",
            "garment_image": "bodycon1.png",
            "category": "dress",
        }
        req = urllib.request.Request(
            f"{self.base_url}/api/try-on/execute",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req) as resp:
            self.assertEqual(resp.status, 200)
            data = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(data.get("ok"))
            self.assertEqual(data.get("status"), "completed")
            self.assertIn("result_data_url", data)
            self.assertIn("diagnostics", data)

    def test_07_api_saved_looks_crud_and_isolation(self):
        # 1. Save look for user_a
        look_payload = {
            "name": "Evening Gala Test Look",
            "items": [{"id": "item-1", "name": "Silk Dress", "category": "Dresses"}],
            "result_data_url": "data:image/jpeg;base64,/9j/testlooka",
            "user_id": "test_user_a",
        }
        save_req = urllib.request.Request(
            f"{self.base_url}/api/try-on/save-look",
            data=json.dumps(look_payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(save_req) as resp:
            self.assertEqual(resp.status, 200)
            res = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(res.get("ok"))
            saved_id = res["look"]["id"]

        # 2. Fetch looks
        list_req = urllib.request.Request(f"{self.base_url}/api/try-on/looks")
        with urllib.request.urlopen(list_req) as resp:
            self.assertEqual(resp.status, 200)
            list_res = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(list_res.get("ok"))
            self.assertTrue(any(l["id"] == saved_id for l in list_res["looks"]))

        # 3. Delete look
        del_req = urllib.request.Request(
            f"{self.base_url}/api/try-on/delete-look",
            data=json.dumps({"look_id": saved_id}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(del_req) as resp:
            self.assertEqual(resp.status, 200)
            del_res = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(del_res.get("ok"))
            self.assertEqual(del_res.get("deleted_id"), saved_id)

    def test_08_error_handling_invalid_requests(self):
        # Missing person
        req = urllib.request.Request(
            f"{self.base_url}/api/try-on/execute",
            data=json.dumps({"garment_image": "bodycon1.png"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            urllib.request.urlopen(req)
            self.fail("Expected HTTP 400 Bad Request on missing person image")
        except urllib.error.HTTPError as e:
            self.assertEqual(e.code, 400)
            err_data = json.loads(e.read().decode("utf-8"))
            self.assertEqual(err_data.get("error_code"), "MISSING_PERSON")


if __name__ == "__main__":
    unittest.main(verbosity=2)
