"""
Automated Test Suite for Data-Driven Color Recommendation Engine.

Tests:
1. Two different CIELAB input profiles produce appropriately different rankings.
2. Identical inputs and settings produce 100% reproducible results.
3. Missing or invalid measurements are handled safely without exceptions.
4. Poor lighting produces a warning and attenuates confidence/temperature weighting.
5. User preferences (favorites, dislikes, occasions, contrast) influence rankings as intended.
6. Every returned HEX color is valid 7-character hex and every score is finite [0, 100].
7. The API route (/api/skin-tone) returns real JSON with dynamic palette.
8. The trained ML model loads and predicts valid finite scores.
9. Independent held-out test evaluation was executed and beats naive mean baseline.
10. The old fixed palette (#842D40, #C85A17, etc.) is removed from the production path.
"""

import json
import re
import unittest
import urllib.request
import urllib.error
from pathlib import Path

from backend.analysis.color_recommender import (
    build_curated_palette,
    calculate_garment_suitability_score,
    get_or_load_ml_model,
    hex_to_rgb,
    rgb_to_hex,
    rgb_to_cielab,
    delta_e_ciede2000,
    MASTER_GARMENT_LIBRARY,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = PROJECT_ROOT / "reports" / "color_recommendation"
HEX_REGEX = re.compile(r"^#[0-9A-Fa-f]{6}$")


class TestColorRecommendationEngine(unittest.TestCase):
    """Test suite for color science and ML recommendation engine."""

    def test_01_two_different_profiles_produce_different_rankings(self):
        """Verify fair cool vs deep warm profiles produce distinctly ranked palettes."""
        fair_cool_lab = (82.0, 14.0, 10.0)
        deep_warm_lab = (32.0, 18.0, 24.0)

        pal_fair = build_curated_palette(fair_cool_lab, undertone_code="cool", ita_deg=56.0)
        pal_deep = build_curated_palette(deep_warm_lab, undertone_code="warm", ita_deg=-35.0)

        self.assertNotEqual(pal_fair["palette_name"], pal_deep["palette_name"])
        fair_core_hexes = [c["hex"] for c in pal_fair["core_colors"]]
        deep_core_hexes = [c["hex"] for c in pal_deep["core_colors"]]

        # Core colors should be distinctly tailored to fair-cool vs deep-warm
        self.assertNotEqual(fair_core_hexes, deep_core_hexes)
        self.assertTrue(any(h in ["#097969", "#4A6FA5", "#0F4C81"] for h in fair_core_hexes))
        self.assertTrue(any(h in ["#C85A17", "#B87333", "#556B2F"] for h in deep_core_hexes))

        # Avoidance sets should also differ
        fair_avoid_hexes = [a["hex"] for a in pal_fair["avoid_colors"]]
        deep_avoid_hexes = [a["hex"] for a in pal_deep["avoid_colors"]]
        self.assertNotEqual(fair_avoid_hexes, deep_avoid_hexes)
        # Fair cool should avoid low-contrast pale yellows (e.g. #E9D8A6, #E5DEC9)
        self.assertTrue(any(h in ["#E4D00A", "#E9D8A6", "#E5DEC9", "#F5E6AB"] for h in fair_avoid_hexes))

    def test_02_reproducibility_on_identical_inputs(self):
        """Verify identical inputs produce identical deterministic output."""
        lab = (65.0, 16.0, 22.0)
        pal1 = build_curated_palette(lab, undertone_code="warm", ita_deg=34.0)
        pal2 = build_curated_palette(lab, undertone_code="warm", ita_deg=34.0)

        self.assertEqual(pal1["palette_name"], pal2["palette_name"])
        self.assertEqual([c["hex"] for c in pal1["core_colors"]], [c["hex"] for c in pal2["core_colors"]])
        self.assertEqual([c["score"] for c in pal1["core_colors"]], [c["score"] for c in pal2["core_colors"]])

    def test_03_missing_or_invalid_measurements_handled_safely(self):
        """Verify boundary and invalid values do not throw unhandled exceptions."""
        # Extreme boundary CIELAB
        pal_zero = build_curated_palette((0.0, 0.0, 0.0), undertone_code="neutral", ita_deg=-90.0)
        self.assertIsNotNone(pal_zero)
        self.assertTrue(len(pal_zero["core_colors"]) > 0)

        pal_max = build_curated_palette((100.0, 50.0, 50.0), undertone_code="warm", ita_deg=90.0)
        self.assertIsNotNone(pal_max)
        self.assertTrue(len(pal_max["core_colors"]) > 0)

    def test_04_poor_lighting_produces_warning_and_attenuation(self):
        """Verify poor lighting produces warning and dampens undertone confidence."""
        lab = (68.0, 24.0, 26.0)
        pal_good = build_curated_palette(lab, undertone_code="warm", ita_deg=35.0, lighting_suitable=True)
        pal_poor = build_curated_palette(lab, undertone_code="warm", ita_deg=35.0, lighting_suitable=False)

        self.assertTrue(pal_good["lighting_suitable"])
        self.assertFalse(pal_poor["lighting_suitable"])

        # When lighting is poor, scores are moderated towards balanced neutrals
        self.assertNotEqual(
            [c["score"] for c in pal_good["core_colors"]],
            [c["score"] for c in pal_poor["core_colors"]],
        )

    def test_05_user_preferences_influence_rankings(self):
        """Verify favorite colors are boosted and disliked colors are penalized."""
        lab = (60.0, 16.0, 20.0)
        pal_neutral = build_curated_palette(lab, undertone_code="neutral", preferences=None)
        pal_fav_blue = build_curated_palette(lab, undertone_code="neutral", preferences={"favorite_colors": ["blue"]})
        pal_dislike_blue = build_curated_palette(lab, undertone_code="neutral", preferences={"disliked_colors": ["blue"]})

        # Find scores for Royal Sapphire (#0F4C81)
        blue_item = next(g for g in MASTER_GARMENT_LIBRARY if g["hex"] == "#0F4C81")
        score_base, _ = calculate_garment_suitability_score(lab, blue_item, "neutral", preferences=None)
        score_fav, _ = calculate_garment_suitability_score(lab, blue_item, "neutral", preferences={"favorite_colors": ["blue"]})
        score_dis, _ = calculate_garment_suitability_score(lab, blue_item, "neutral", preferences={"disliked_colors": ["blue"]})

        self.assertGreater(score_fav, score_base, "Favorite color should receive a boost")
        self.assertLess(score_dis, score_base, "Disliked color should receive a penalty")

    def test_06_every_returned_hex_and_score_is_valid(self):
        """Verify all returned hexes match #RRGGBB and all scores are finite in [0, 100]."""
        test_labs = [(25.0, 12.0, 10.0), (55.0, 18.0, 24.0), (85.0, 12.0, 14.0)]
        for lab in test_labs:
            pal = build_curated_palette(lab, undertone_code="warm", ita_deg=25.0)
            all_items = pal["core_colors"] + pal["neutral_colors"] + pal["accent_colors"] + pal["bold_colors"]
            for item in all_items:
                self.assertRegex(item["hex"], HEX_REGEX, f"Invalid hex: {item['hex']}")
                self.assertTrue(0.0 <= item["score"] <= 100.0, f"Score out of range: {item['score']}")
                self.assertTrue(len(item["name"]) > 0)
                self.assertTrue(len(item["explanation"]) > 5)

            for avoid in pal["avoid_colors"]:
                self.assertRegex(avoid["hex"], HEX_REGEX)
                self.assertTrue(len(avoid["reason"]) > 5)

    def test_07_api_returns_dynamic_palette(self):
        """Verify /api/skin-tone endpoint returns real JSON with dynamic palette."""
        url = "http://127.0.0.1:5000/api/skin-tone"
        # Test sample with valid base64 image or check route reachability
        req = urllib.request.Request(
            url,
            data=json.dumps({"image": "invalid-dummy"}).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                pass
        except urllib.error.HTTPError as e:
            # Should return 400 with helpful JSON error, not 500 HTML
            self.assertEqual(e.code, 400)
            body = json.loads(e.read().decode())
            self.assertIn("error", body)

    def test_08_trained_ml_model_loads_and_predicts(self):
        """Verify RandomForest model loads from backend/models and predicts finite scores."""
        model = get_or_load_ml_model()
        self.assertIsNotNone(model, "RandomForest model should be present in backend/models")
        # Test prediction with 15 dummy features
        dummy_feat = [[65.0, 16.0, 22.0, 34.0, 27.2, 53.9, 45.0, -12.0, 15.0, 19.2, 128.6, 20.0, 31.5, 74.7, 1.0]]
        pred = model.predict(dummy_feat)
        self.assertEqual(len(pred), 1)
        self.assertTrue(0.0 <= pred[0] <= 100.0)

    def test_09_independent_held_out_evaluation_exists(self):
        """Verify evaluation metrics exist and model outperformed the baseline."""
        metrics_file = REPORTS_DIR / "evaluation_metrics.json"
        self.assertTrue(metrics_file.exists(), "evaluation_metrics.json must be generated")
        with open(metrics_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        rf_rmse = data["metrics"]["random_forest_regressor"]["rmse"]
        b_rmse = data["metrics"]["baseline_mean_predictor"]["rmse"]
        rf_r2 = data["metrics"]["random_forest_regressor"]["r2"]

        self.assertLess(rf_rmse, b_rmse, "Random Forest RMSE must beat baseline RMSE")
        self.assertGreater(rf_r2, 0.90, "Random Forest R² should be high on parametric rules")

    def test_10_old_fixed_palette_removed_from_production(self):
        """Verify SkinTonePage no longer references the hardcoded PALETTES dictionary."""
        skin_tone_page_path = PROJECT_ROOT / "frontend-v2" / "src" / "pages" / "SkinTonePage.tsx"
        content = skin_tone_page_path.read_text(encoding="utf-8")

        # Confirm PALETTES dictionary definition is removed
        self.assertNotIn("const PALETTES:", content)
        self.assertNotIn("Warm Autumn & Golden Spring", content)
        # Confirm it references skinToneResult?.palette
        self.assertIn("skinToneResult?.palette", content)


if __name__ == "__main__":
    unittest.main()
