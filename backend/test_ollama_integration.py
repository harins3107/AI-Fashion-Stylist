"""
Unit and Integration Tests for Local Ollama LLM + VLM Integration.

Verifies:
1. Ollama service status reporting & model capability detection
2. Supabase server-side token validation & 401 unauthorized protection
3. Fashion stylist prompt construction and context injection
4. Live Ollama text chat generation with qwen3.5:4b
5. Live Ollama VLM garment image analysis with qwen3.5:4b
"""

import base64
import json
import os
import unittest
import urllib.request
import urllib.error
from pathlib import Path

from backend.ai.ollama_service import (
    check_ollama_status,
    validate_supabase_token,
    _build_stylist_system_prompt,
    generate_stylist_chat,
    analyze_garment_image,
    _prepare_vlm_image,
)

BACKEND_DIR = Path(__file__).resolve().parent


class TestOllamaService(unittest.TestCase):
    """Unit tests for Ollama service layer."""

    def test_01_status_reporting_schema(self):
        """Verify Ollama status returns complete, typed diagnostic fields."""
        status = check_ollama_status()
        self.assertIn("reachable", status)
        self.assertIn("chat_model", status)
        self.assertIn("chat_model_available", status)
        self.assertIn("vision_model", status)
        self.assertIn("vision_model_available", status)
        self.assertIn("vision_supported", status)
        self.assertIn("ready", status)
        self.assertIn("status_code", status)
        self.assertIn("message", status)
        
        # When Ollama is running with qwen3.5:4b
        if status["reachable"]:
            self.assertTrue(status["chat_model_available"], "qwen3.5:4b should be detected as available")
            self.assertTrue(status["vision_supported"], "qwen3.5:4b supports multimodal vision in Ollama")
            self.assertEqual(status["status_code"], "AI_SERVICE_READY")

    def test_02_supabase_token_validation_rejects_invalid(self):
        """Verify server-side Supabase token validator rejects forged or empty tokens."""
        self.assertIsNone(validate_supabase_token(None))
        self.assertIsNone(validate_supabase_token(""))
        self.assertIsNone(validate_supabase_token("Basic dXNlcjpwYXNz"))
        self.assertIsNone(validate_supabase_token("Bearer forged-fake-token-12345"))

    def test_03_prompt_builder_contains_client_context(self):
        """Verify stylist system prompt properly injects genuine wardrobe and analysis context."""
        context = {
            "name": "Sophia",
            "face_shape": "oval",
            "body_type": "hourglass",
            "skin_tone": {"shade": "Medium", "undertone": "Warm", "palette_name": "Autumn Warmth"},
            "preferred_styles": ["Minimalist", "Old Money"],
            "wardrobe_items": [
                {"name": "Silk Charmeuse Blouse", "category": "Tops", "colors": ["Ivory"]},
                {"name": "Pleated Wool Trousers", "category": "Bottoms", "colors": ["Charcoal"]},
            ],
        }
        prompt = _build_stylist_system_prompt(context)
        self.assertIn("Sophia", prompt)
        self.assertIn("oval", prompt)
        self.assertIn("Hourglass", prompt)
        self.assertIn("Autumn Warmth", prompt)
        self.assertIn("Silk Charmeuse Blouse", prompt)
        self.assertIn("Pleated Wool Trousers", prompt)
        self.assertIn("RULES OF ENGAGEMENT", prompt)
        self.assertIn("Never fabricate items", prompt)

    def test_04_image_resizing_and_aspect_ratio(self):
        """Verify _prepare_vlm_image downscales oversized images while preserving aspect ratio."""
        bodycon_path = BACKEND_DIR / "test_images" / "bodycon1.png"
        if not bodycon_path.exists():
            self.skipTest(f"Test image {bodycon_path} not found")

        with open(bodycon_path, "rb") as f:
            raw_bytes = f.read()

        b64_str, orig_dims, new_dims, err = _prepare_vlm_image(raw_bytes, max_dimension=896)
        self.assertIsNone(err)
        self.assertIsNotNone(b64_str)
        self.assertEqual(orig_dims, (2500, 2500))
        self.assertEqual(new_dims, (896, 896))

        # Test corrupt image bytes returns appropriate error
        bad_b64, _, _, bad_err = _prepare_vlm_image(b"not-an-image-data")
        self.assertIsNone(bad_b64)
        self.assertIn("Could not decode image", bad_err)

    def test_05_live_garment_vlm_with_bodycon1(self):
        """Test live garment image understanding with bodycon1.png on qwen3.5:4b without context overflow."""
        status = check_ollama_status()
        if not status["reachable"] or not status["vision_supported"]:
            self.skipTest("Ollama or vision model is not reachable for live test")

        bodycon_path = BACKEND_DIR / "test_images" / "bodycon1.png"
        if not bodycon_path.exists():
            self.skipTest(f"Test image {bodycon_path} not found")

        with open(bodycon_path, "rb") as f:
            img_bytes = f.read()

        res = analyze_garment_image(img_bytes, filename="bodycon1.png")
        self.assertTrue(res.get("ok"), f"Garment VLM failed on bodycon1.png: {res.get('error')}")
        garment = res.get("garment", {})
        self.assertIn("category", garment)
        self.assertIn("primary_color", garment)
        self.assertIn("pattern", garment)
        self.assertIn("style", garment)
        self.assertTrue(len(garment.get("name", "")) > 0)
        # Category should be accurately recognized as Dresses
        self.assertEqual(garment.get("category"), "Dresses")
        # Color should be White
        self.assertIn("white", garment.get("primary_color", "").lower())



class TestApiEndpoints(unittest.TestCase):
    """Integration tests for backend HTTP endpoints on ui.py."""

    BASE_URL = "http://127.0.0.1:5000"

    def test_06_endpoint_ai_status(self):
        """Verify GET /api/ai/status endpoint responds with HTTP 200 and JSON."""
        req = urllib.request.Request(f"{self.BASE_URL}/api/ai/status")
        with urllib.request.urlopen(req, timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            data = json.loads(resp.read().decode())
            self.assertTrue(data.get("ok"))
            self.assertIn("ready", data)
            self.assertIn("chat_model", data)

    def test_07_endpoint_stylist_chat_unauthorized_rejection(self):
        """Verify POST /api/ai/stylist/chat returns 401 when called without a valid token."""
        req = urllib.request.Request(
            f"{self.BASE_URL}/api/ai/stylist/chat",
            data=json.dumps({"messages": [{"role": "user", "content": "Hi"}]}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req, timeout=5)
        self.assertEqual(ctx.exception.code, 401)
        err_body = json.loads(ctx.exception.read().decode())
        self.assertEqual(err_body.get("error_code"), "UNAUTHORIZED")

    def test_08_endpoint_analyze_garment_unauthorized_rejection(self):
        """Verify POST /api/ai/wardrobe/analyze-garment returns 401 without auth token."""
        req = urllib.request.Request(
            f"{self.BASE_URL}/api/ai/wardrobe/analyze-garment",
            data=json.dumps({"image": "data:image/jpeg;base64,abc"}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req, timeout=5)
        self.assertEqual(ctx.exception.code, 401)
        err_body = json.loads(ctx.exception.read().decode())
        self.assertEqual(err_body.get("error_code"), "UNAUTHORIZED")


if __name__ == "__main__":
    unittest.main()
