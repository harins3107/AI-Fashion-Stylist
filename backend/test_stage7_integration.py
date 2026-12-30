"""
Stage 7 — Fast Regression & Fallback Unit Tests for Controlled Integration.

Runs without loading heavy ML weights (mocked failures & flags verified cleanly):
- Default flags all OFF -> exact baseline_7dim_v1 behavior restored
- Outfit Intelligence v2 enabled -> whole_outfit_evaluation populated, hard constraints intact
- Model 1 / Model 2 / v2 failure -> automatic graceful fallback without breaking Match My Outfit
- Model 3 remains strictly disabled & out of production path even if env var is set (0 real feedback)
- `/api/match/capabilities` exposes no secrets, API keys, or local filesystem paths
"""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.ai.model_manager import AIModelManager
from backend.app import create_app
from backend.core.config import Settings
from backend.matching.feedback_store import MatchFeedbackStore
from backend.matching.service import get_matching_capabilities, run_match_my_outfit
from backend.test_match_my_outfit import (
    _MockAIProvider,
    _MockShoppingProvider,
    _make_clean_beige_garment_image,
    _sample_kurta_ai_responder,
    _sample_products,
)


class TestStage7ControlledIntegration(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.fb_store = MatchFeedbackStore(storage_path=Path(self.tmp_dir.name) / "feedback.json")
        self.settings = Settings(
            ai_primary_provider="gemini",
            ai_fallback_provider="ollama",
            ai_fallback_enabled=True,
            gemini_api_key="test-fake-key-1234567890",
            gemini_model="gemini-3.5-flash-lite",
            ollama_chat_model="qwen3.5:4b",
            ollama_vision_model="qwen3.5:4b",
        )
        self.gemini = _MockAIProvider("gemini", model="gemini-3.5-flash-lite", responder=_sample_kurta_ai_responder)
        self.ollama = _MockAIProvider("ollama", model="qwen3.5:4b", responder=_sample_kurta_ai_responder)
        self.manager = AIModelManager(
            settings=self.settings,
            providers={"gemini": self.gemini, "ollama": self.ollama},
        )

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_01_default_flags_all_off_preserves_exact_baseline_behavior(self):
        env_clean = {
            "ML_OUTFIT_INTELLIGENCE_V2_ENABLED": "false",
            "ML_MODEL1_DETECTOR_ENABLED": "false",
            "ML_MODEL2_VISUAL_MATCHER_ENABLED": "false",
            "ML_MODEL2_PROJECTION_HEAD_ENABLED": "false",
            "ML_MODEL3_RANKER_ENABLED": "false",
        }
        with patch.dict(os.environ, env_clean, clear=False):
            shop = _MockShoppingProvider(_sample_products())
            res = asyncio.run(
                run_match_my_outfit(
                    image_data_url=_make_clean_beige_garment_image(),
                    styling_request="Find matching shoes and a dupatta under ₹1,500",
                    manager=self.manager,
                    provider_override=shop,
                    feedback_store=self.fb_store,
                )
            )
            self.assertTrue(res.ok)
            self.assertIsNone(res.whole_outfit_evaluation)
            self.assertEqual(res.ai_metadata["compatibility_engine_version"], "baseline_7dim_v1")
            self.assertFalse(res.ai_metadata["model2_used"])
            self.assertFalse(res.ai_metadata["model3_enabled"])
            self.assertEqual(res.all_recommendations[0].breakdown.engine_version, "baseline_7dim_v1")

    def test_02_outfit_intelligence_v2_enabled_populates_whole_outfit_and_keeps_hard_constraints(self):
        env_v2 = {
            "ML_OUTFIT_INTELLIGENCE_V2_ENABLED": "true",
            "ML_MODEL1_DETECTOR_ENABLED": "false",
            "ML_MODEL2_VISUAL_MATCHER_ENABLED": "false",
            "ML_MODEL3_RANKER_ENABLED": "true",  # MUST still remain blocked (0 real feedback)!
        }
        with patch.dict(os.environ, env_v2, clear=False):
            shop = _MockShoppingProvider(_sample_products())
            res = asyncio.run(
                run_match_my_outfit(
                    image_data_url=_make_clean_beige_garment_image(),
                    styling_request="Find matching shoes and a dupatta for a college cultural event under ₹1,500",
                    manager=self.manager,
                    provider_override=shop,
                    feedback_store=self.fb_store,
                )
            )
            self.assertTrue(res.ok)
            self.assertEqual(res.ai_metadata["compatibility_engine_version"], "outfit_intelligence_v2")
            self.assertFalse(res.ai_metadata["model3_enabled"])
            self.assertIsNotNone(res.whole_outfit_evaluation)
            assert res.whole_outfit_evaluation is not None
            self.assertTrue(res.whole_outfit_evaluation["hard_constraints_passed"])
            self.assertGreater(res.whole_outfit_evaluation["overall_score"], 65.0)
            self.assertGreaterEqual(len(res.whole_outfit_evaluation["recommended_combination"]), 2)

            # Verify hard constraints still strictly enforced (no over-budget, no stiletto, no black!)
            footwear_ids = [it.product["id"] for it in res.recommendations_by_category["footwear"]]
            self.assertIn("prod-jutti-1", footwear_ids)
            self.assertNotIn("prod-jutti-expensive", footwear_ids)
            self.assertNotIn("prod-stiletto", footwear_ids)
            self.assertNotIn("prod-black-jutti", footwear_ids)

    def test_03_failure_and_fallback_resilience_for_v2_model1_and_model2(self):
        env_all = {
            "ML_OUTFIT_INTELLIGENCE_V2_ENABLED": "true",
            "ML_MODEL1_DETECTOR_ENABLED": "true",
            "ML_MODEL2_VISUAL_MATCHER_ENABLED": "true",
        }
        with patch.dict(os.environ, env_all, clear=False), \
             patch("backend.ml.inference.garment_detector.OptionalGarmentDetector.detect", side_effect=RuntimeError("Simulated M1 crash")), \
             patch("backend.ml.inference.visual_matcher.OptionalVisualMatcher.embed_image", side_effect=RuntimeError("Simulated M2 crash")), \
             patch("backend.ml.compatibility.outfit_intelligence.evaluate_complete_outfit", side_effect=RuntimeError("Simulated V2 crash")):
            shop = _MockShoppingProvider(_sample_products())
            res = asyncio.run(
                run_match_my_outfit(
                    image_data_url=_make_clean_beige_garment_image(),
                    styling_request="Find matching shoes and a dupatta under ₹1,500",
                    manager=self.manager,
                    provider_override=shop,
                    feedback_store=self.fb_store,
                )
            )
            self.assertTrue(res.ok)
            self.assertGreater(len(res.all_recommendations), 0)
            self.assertEqual(res.all_recommendations[0].breakdown.engine_version, "baseline_7dim_v1")
            self.assertFalse(res.ai_metadata["model2_used"])

    def test_04_capabilities_endpoint_is_secret_and_path_safe(self):
        app = create_app(settings=self.settings, ai_manager=self.manager)
        with TestClient(app) as client:
            # Stage 8 default: Outfit Intelligence v2 active, all heavy/learned ML models disabled
            r = client.get("/api/match/capabilities")
            self.assertEqual(r.status_code, 200)
            body = r.json()
            raw = json.dumps(body)
            self.assertNotIn("C:\\", raw)
            self.assertNotIn("test-fake-key", raw)
            self.assertNotIn(".sqlite", raw)
            ml = body["ml_capabilities"]
            self.assertEqual(ml["compatibility_engine"]["active_engine"], "outfit_intelligence_v2")
            self.assertEqual(ml["compatibility_engine"]["active_version"], "2.0.0")
            self.assertTrue(ml["compatibility_engine"]["v2_feature_flag_enabled"])
            self.assertTrue(ml["compatibility_engine"]["fallback_available"])
            self.assertEqual(ml["compatibility_engine"]["fallback_engine"], "baseline_7dim_v1")
            self.assertFalse(ml["model_1_garment_detector"]["enabled"])
            self.assertFalse(ml["model_1_garment_detector"]["loaded"])
            self.assertFalse(ml["model_2_visual_matcher"]["enabled"])
            self.assertFalse(ml["model_2_visual_matcher"]["loaded"])
            self.assertFalse(ml["model_2_visual_matcher"]["projection_head"]["enabled"])
            self.assertTrue(ml["model_2_visual_matcher"]["projection_head"]["disabled_for_indian_ethnic"])
            self.assertFalse(ml["model_3_compatibility_ranker"]["enabled"])
            self.assertFalse(ml["model_3_compatibility_ranker"]["in_production_path"])
            self.assertEqual(ml["model_3_compatibility_ranker"]["promotion_gate_status"], "PROMOTION_BLOCKED")

            # Verify instant rollback switch restores baseline_7dim_v1 cleanly
            with patch.dict(os.environ, {"ML_OUTFIT_INTELLIGENCE_V2_ENABLED": "false"}, clear=False):
                r_rb = client.get("/api/match/capabilities")
                self.assertEqual(r_rb.status_code, 200)
                ml_rb = r_rb.json()["ml_capabilities"]
                self.assertEqual(ml_rb["compatibility_engine"]["active_engine"], "baseline_7dim_v1")
                self.assertFalse(ml_rb["compatibility_engine"]["v2_feature_flag_enabled"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
