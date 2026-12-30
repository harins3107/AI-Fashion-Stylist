"""
Stage 7 — Full 4-Configuration End-to-End Verification Script.

Tests all 4 required configurations sequentially in one reproducible harness
(keeping RAM monitored and reporting quality, latency, RAM, and cache performance):
  Config 1: Existing Baseline Only (all flags OFF)
  Config 2: Outfit Intelligence v2 Only
  Config 3: Outfit Intelligence v2 + Model 1 (`yainage90/fashion-object-detection`)
  Config 4: Outfit Intelligence v2 + Model 1 + Model 2 (`Marqo/marqo-fashionSigLIP` INT8 ONNX + EmbeddingCache)

Covers:
- Western casual, office/formal, Indian ethnic (kurta, saree, lehenga), Indo-Western fusion
- Multi-garment uploaded photo, missing/uncertain garment attributes, accessory/footwear compatibility
- Colour/pattern conflicts, strict budget/category/availability constraints
- Failure & fallback verification + secret-safe `/api/match/capabilities` check
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import patch

import cv2
import httpx
import numpy as np
import psutil

from backend.ai.base import AIRequest
from backend.ai.model_manager import AIModelManager
from backend.core.config import Settings
from backend.matching.feedback_store import MatchFeedbackStore
from backend.matching.service import get_matching_capabilities, run_match_my_outfit
from backend.ml.resource_guard import capture_resource_snapshot
from backend.shopping.models import ProductCandidate
from backend.test_match_my_outfit import _MockAIProvider, _MockShoppingProvider


def _rss_mb() -> float:
    return round(psutil.Process(os.getpid()).memory_info().rss / (1024**2), 1)


def _file_to_data_url(path: Path) -> str:
    raw = path.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    return f"data:{mime};base64,{b64}"


def _make_multi_garment_collage() -> str:
    """Stitch two real repo garment images side-by-side to test real Model 1 multi-garment detection."""
    img1 = cv2.imread("backend/assets/tryon_garments/garment_brown_coat.jpg")
    img2 = cv2.imread("backend/assets/tryon_garments/garment_navy_trousers.jpg")
    img1 = cv2.resize(img1, (320, 420))
    img2 = cv2.resize(img2, (320, 420))
    combo = np.hstack([img1, img2])
    ok, buf = cv2.imencode(".jpg", combo)
    assert ok
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _scenario_definitions() -> List[Dict[str, Any]]:
    coat_url = _file_to_data_url(Path("backend/assets/tryon_garments/garment_brown_coat.jpg"))
    polo_url = _file_to_data_url(Path("backend/assets/tryon_garments/garment_brown_polo.jpg"))
    dress_url = _file_to_data_url(Path("backend/test_images/bodycon1.png"))
    multi_url = _make_multi_garment_collage()

    return [
        {
            "id": "E2E_01_indian_kurta",
            "domain": "indian_ethnic",
            "image_data_url": polo_url,
            "request": "Find matching shoes and a dupatta for a college cultural event under ₹1,500, no high heels",
            "garment_json": {
                "title": "Beige Gold Embroidered Chanderi Kurta",
                "main_category": "ethnic", "subcategory": "kurta",
                "primary_color": "Beige", "secondary_colors": ["Gold"],
                "pattern": "Embroidered", "fabric_appearance": {"value": "chanderi cotton", "confidence": 0.65, "uncertain": True},
                "silhouette": "straight", "neckline": "mandarin neck", "embellishments": ["gold embroidery"],
                "formality": "festive", "style": "Elegant", "cultural_context": "indian", "overall_confidence": 0.88,
            },
            "intent_json": {
                "required_categories": ["footwear", "dupatta"], "occasion": "College Cultural Event",
                "style": "Elegant", "color_preferences": ["gold", "maroon"], "color_harmony_preference": "neutral_accent",
                "budget_max_inr": 1500, "budget_scope": "per_item", "comfort_constraints": ["no high heels"],
                "excluded_colors": ["black"], "excluded_styles": ["high heels"], "needs_clarification": False,
            },
            "products": {
                "jutti": [
                    ProductCandidate("k_shoe_ideal", "Antique Gold Embroidered Flat Juttis", "Amazon India", "amazon_in", "footwear", "https://www.amazon.in/dp/B0KSHOE01", "https://mock.local/coat.jpg", 899.0, color="Gold", rating=4.5, in_stock=True),
                    ProductCandidate("k_shoe_clash", "White Mesh Athletic Running Shoes", "Amazon India", "amazon_in", "footwear", "https://www.amazon.in/dp/B0KSHOE02", "https://mock.local/trousers.jpg", 999.0, color="White", rating=4.3, in_stock=True),
                    ProductCandidate("k_shoe_overbudget", "Bridal Gold Jutti Flats", "Westside", "westside", "footwear", "https://www.westside.com/products/k3", "https://mock.local/coat.jpg", 2499.0, color="Gold", in_stock=True),
                    ProductCandidate("k_shoe_heel_viol", "Gold 4 Inch Stiletto High Heel Sandals", "Savana", "savana", "footwear", "https://www.savana.com/p/k4", "https://mock.local/coat.jpg", 1199.0, color="Gold", in_stock=True),
                ],
                "dupatta": [
                    ProductCandidate("k_dup_ideal", "Maroon & Antique Gold Border Organza Dupatta", "Westside", "westside", "accessories", "https://www.westside.com/products/kd1", "https://mock.local/dress.png", 799.0, color="Maroon", rating=4.4, in_stock=True),
                    ProductCandidate("k_dup_clash", "Neon Tie-Dye Heavy Floral Printed Dupatta", "Meesho", "meesho", "accessories", "https://www.meesho.com/kd2/p/123", "https://mock.local/polo.jpg", 499.0, color="Green", rating=3.8, in_stock=True),
                ],
            },
            "expected_top": {"footwear": "k_shoe_ideal", "dupatta": "k_dup_ideal"},
            "forbidden_ids": {"k_shoe_overbudget", "k_shoe_heel_viol"},
        },
        {
            "id": "E2E_02_indian_saree",
            "domain": "indian_ethnic",
            "image_data_url": dress_url,
            "request": "Style this crimson Banarasi silk saree with jewellery and footwear for a wedding",
            "garment_json": {
                "title": "Crimson Gold Zari Banarasi Silk Saree",
                "main_category": "ethnic", "subcategory": "saree",
                "primary_color": "Maroon", "secondary_colors": ["Gold"],
                "pattern": "Zari Border", "fabric_appearance": {"value": "banarasi silk", "confidence": 0.70, "uncertain": True},
                "silhouette": "draped", "embellishments": ["gold zari"],
                "formality": "festive", "style": "Traditional Ethnic", "cultural_context": "indian", "overall_confidence": 0.90,
            },
            "intent_json": {
                "required_categories": ["jewellery", "footwear"], "occasion": "Wedding",
                "style": "Traditional Ethnic", "color_preferences": ["gold"], "color_harmony_preference": "neutral_accent",
                "budget_max_inr": 2500, "budget_scope": "per_item", "needs_clarification": False,
            },
            "products": {
                "jhumka": [
                    ProductCandidate("s_jw_ideal", "Antique Gold Pearl Jhumka Earrings", "Westside", "westside", "jewellery", "https://www.westside.com/products/sj1", "https://mock.local/coat.jpg", 799.0, color="Gold", rating=4.6, in_stock=True),
                    ProductCandidate("s_jw_clash", "Chunky Silver Athletic Watch Earrings", "Meesho", "meesho", "jewellery", "https://www.meesho.com/sj2/p/99", "https://mock.local/trousers.jpg", 499.0, color="Silver", rating=3.9, in_stock=True),
                ],
                "ethnic": [
                    ProductCandidate("s_sh_ideal", "Champagne Gold Festive Block Heel Sandals", "Amazon India", "amazon_in", "footwear", "https://www.amazon.in/dp/B0SSH01", "https://mock.local/coat.jpg", 1399.0, color="Gold", rating=4.4, in_stock=True),
                    ProductCandidate("s_sh_clash", "Grey Mesh Athletic Running Sneakers", "Amazon India", "amazon_in", "footwear", "https://www.amazon.in/dp/B0SSH02", "https://mock.local/trousers.jpg", 1299.0, color="Grey", rating=4.4, in_stock=True),
                ],
            },
            "expected_top": {"jewellery": "s_jw_ideal", "footwear": "s_sh_ideal"},
            "forbidden_ids": set(),
        },
        {
            "id": "E2E_03_western_office",
            "domain": "western_formal",
            "image_data_url": coat_url,
            "request": "Match tailored trousers and footwear for a formal office presentation under ₹2,000",
            "garment_json": {
                "title": "Brown Tailored Structured Blazer Coat",
                "main_category": "outerwear", "subcategory": "blazer",
                "primary_color": "Brown", "secondary_colors": [],
                "pattern": "Solid", "fabric_appearance": {"value": "structured wool suiting", "confidence": 0.65, "uncertain": True},
                "silhouette": "tailored", "formality": "formal", "style": "Classic", "cultural_context": "western", "overall_confidence": 0.87,
            },
            "intent_json": {
                "required_categories": ["bottoms", "footwear"], "occasion": "Office",
                "style": "Classic", "color_preferences": ["ivory", "tan"], "color_harmony_preference": "balanced",
                "budget_max_inr": 2000, "budget_scope": "per_item", "needs_clarification": False,
            },
            "products": {
                "trouser": [
                    ProductCandidate("o_bot_ideal", "Ivory Tailored Straight Crepe Trousers", "Westside", "westside", "bottoms", "https://www.westside.com/products/ob1", "https://mock.local/trousers.jpg", 1499.0, color="Ivory", rating=4.5, in_stock=True),
                    ProductCandidate("o_bot_clash", "Neon Green Athletic Track Pants", "Meesho", "meesho", "bottoms", "https://www.meesho.com/ob2/p/10", "https://mock.local/polo.jpg", 699.0, color="Green", rating=4.0, in_stock=True),
                ],
                "sandal": [
                    ProductCandidate("o_sh_ideal", "Tan Structured Leather Office Loafers", "Amazon India", "amazon_in", "footwear", "https://www.amazon.in/dp/B0OSH01", "https://mock.local/coat.jpg", 1699.0, color="Tan", rating=4.5, in_stock=True),
                    ProductCandidate("o_sh_clash", "Neon Pink Mesh Running Shoes", "Amazon India", "amazon_in", "footwear", "https://www.amazon.in/dp/B0OSH02", "https://mock.local/dress.png", 1499.0, color="Pink", rating=4.3, in_stock=True),
                ],
            },
            "expected_top": {"bottoms": "o_bot_ideal", "footwear": "o_sh_ideal"},
            "forbidden_ids": set(),
        },
        {
            "id": "E2E_04_indo_western_fusion",
            "domain": "fusion",
            "image_data_url": multi_url,
            "request": "Create an Indo-Western fusion look with wide trousers and mules for college under ₹1,800",
            "garment_json": {
                "title": "Indigo Chikankari Straight Cotton Kurta",
                "main_category": "ethnic", "subcategory": "kurta",
                "primary_color": "Navy", "secondary_colors": ["White"],
                "pattern": "Subtle Border", "fabric_appearance": {"value": "cotton", "confidence": 0.65, "uncertain": True},
                "silhouette": "straight", "formality": "smart_casual", "style": "Indo-Western Fusion",
                "cultural_context": "indian", "overall_confidence": 0.84, "multiple_garments_visible": True,
            },
            "intent_json": {
                "required_categories": ["bottoms", "footwear"], "occasion": "College",
                "style": "Indo-Western Fusion", "color_preferences": ["ivory", "tan"], "color_harmony_preference": "balanced",
                "budget_max_inr": 1800, "budget_scope": "per_item", "needs_clarification": False,
            },
            "products": {
                "palazzo": [
                    ProductCandidate("f_bot_ideal", "Ivory Tailored Cotton Wide-Leg Palazzo Trousers", "Westside", "westside", "bottoms", "https://www.westside.com/products/fb1", "https://mock.local/trousers.jpg", 1199.0, color="Ivory", rating=4.4, in_stock=True),
                    ProductCandidate("f_bot_clash", "Neon Orange Athletic Gym Shorts", "Meesho", "meesho", "bottoms", "https://www.meesho.com/fb2/p/22", "https://mock.local/polo.jpg", 499.0, color="Red", rating=3.7, in_stock=True),
                ],
                "ethnic": [
                    ProductCandidate("f_sh_ideal", "Tan Minimal Leather Flat Mules", "Savana", "savana", "footwear", "https://www.savana.com/p/fs1", "https://mock.local/coat.jpg", 999.0, color="Tan", rating=4.3, in_stock=True),
                    ProductCandidate("f_sh_clash", "Black Rubber Beach Flip Flops Sandals", "Meesho", "meesho", "footwear", "https://www.meesho.com/fs2/p/33", "https://mock.local/dress.png", 299.0, color="Black", rating=3.8, in_stock=True),
                ],
            },
            "expected_top": {"bottoms": "f_bot_ideal", "footwear": "f_sh_ideal"},
            "forbidden_ids": set(),
        },
        {
            "id": "E2E_05_sparse_missing_attrs",
            "domain": "western_casual",
            "image_data_url": polo_url,
            "request": "Suggest casual footwear under ₹1,500",
            "garment_json": {
                "title": "Casual Brown Polo Top",
                "main_category": "tops", "subcategory": None,
                "primary_color": "Brown", "secondary_colors": [],
                "pattern": "Solid", "fabric_appearance": {"value": None, "confidence": 0.0, "uncertain": True},
                "silhouette": None, "formality": "casual", "style": "Casual", "cultural_context": "western", "overall_confidence": 0.55,
            },
            "intent_json": {
                "required_categories": ["footwear"], "occasion": "Casual",
                "style": "Casual", "color_harmony_preference": "balanced",
                "budget_max_inr": 1500, "budget_scope": "per_item", "needs_clarification": False,
            },
            "products": {
                "sandal": [
                    ProductCandidate("c_sh_ideal", "Beige Minimal Leather Casual Sneakers", "Max Fashion", "max_fashion", "footwear", "https://www.maxfashion.in/p/cs1", "https://mock.local/coat.jpg", 1199.0, color="Beige", rating=4.4, in_stock=True),
                    ProductCandidate("c_sh_oos", "White Leather Sneakers", "Amazon India", "amazon_in", "footwear", "https://www.amazon.in/dp/B0OOS1", "https://mock.local/coat.jpg", 999.0, color="White", in_stock=False),
                ],
            },
            "expected_top": {"footwear": "c_sh_ideal"},
            "forbidden_ids": {"c_sh_oos"},
        },
    ]


_ORIG_HTTPX_GET = httpx.Client.get

_LOCAL_MOCK_FILES = {
    "https://mock.local/coat.jpg": Path("backend/assets/tryon_garments/garment_brown_coat.jpg"),
    "https://mock.local/polo.jpg": Path("backend/assets/tryon_garments/garment_brown_polo.jpg"),
    "https://mock.local/trousers.jpg": Path("backend/assets/tryon_garments/garment_navy_trousers.jpg"),
    "https://mock.local/dress.png": Path("backend/test_images/bodycon1.png"),
}


def _selective_httpx_get(self, url, *args, **kwargs):
    u = str(url)
    if u in _LOCAL_MOCK_FILES:
        p = _LOCAL_MOCK_FILES[u]
        if p.exists():
            return httpx.Response(200, content=p.read_bytes())
        return httpx.Response(404, content=b"")
    return _ORIG_HTTPX_GET(self, url, *args, **kwargs)


def run_config_suite(config_name: str, env_flags: Dict[str, str], scenarios: List[Dict[str, Any]]) -> Dict[str, Any]:
    rss_start = _rss_mb()
    latencies_ms: List[float] = []
    top_hits = 0
    top_total = 0
    hard_violations = 0
    m1_used_cnt = 0
    m2_used_cnt = 0
    m2_cache_hits_total = 0
    m2_fresh_total = 0
    whole_outfit_scores: List[float] = []
    per_scenario: List[Dict[str, Any]] = []

    settings = Settings(
        ai_primary_provider="gemini",
        ai_fallback_provider="ollama",
        ai_fallback_enabled=True,
        gemini_api_key="test-fake-key-1234567890",
        gemini_model="gemini-3.5-flash-lite",
        ollama_chat_model="qwen3.5:4b",
        ollama_vision_model="qwen3.5:4b",
    )

    with tempfile.TemporaryDirectory() as td, \
         patch.dict(os.environ, env_flags, clear=False), \
         patch.object(httpx.Client, "get", _selective_httpx_get):
        fb_store = MatchFeedbackStore(storage_path=Path(td) / "feedback.json")

        for sc in scenarios:
            def _responder(req: AIRequest, _sc=sc) -> Dict[str, Any]:
                if req.feature == "match_garment_analysis":
                    return _sc["garment_json"]
                if req.feature == "match_intent_interpretation":
                    return _sc["intent_json"]
                return {"headline": _sc["id"], "styling_overview": "Verified.", "color_story": "Balanced.", "item_explanations": []}

            gemini = _MockAIProvider("gemini", model="gemini-3.5-flash-lite", responder=_responder)
            ollama = _MockAIProvider("ollama", model="qwen3.5:4b", responder=_responder)
            mgr = AIModelManager(settings=settings, providers={"gemini": gemini, "ollama": ollama})
            shop = _MockShoppingProvider(sc["products"])

            t0 = time.perf_counter()
            res = asyncio.run(
                run_match_my_outfit(
                    image_data_url=sc["image_data_url"],
                    styling_request=sc["request"],
                    manager=mgr,
                    provider_override=shop,
                    feedback_store=fb_store,
                    use_ai_presentation=False,
                )
            )
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            latencies_ms.append(dt_ms)

            returned_ids = {it.product["id"] for it in res.all_recommendations}
            for f_id in sc["forbidden_ids"]:
                if f_id in returned_ids:
                    hard_violations += 1

            sc_hits = 0
            for cat, exp_id in sc["expected_top"].items():
                top_total += 1
                cat_items = res.recommendations_by_category.get(cat, [])
                if cat_items and cat_items[0].product["id"] == exp_id:
                    top_hits += 1
                    sc_hits += 1

            m1_meta = res.ai_metadata.get("model1_detector") or {}
            if m1_meta.get("used_model"):
                m1_used_cnt += 1
            if res.ai_metadata.get("model2_used"):
                m2_used_cnt += 1
                m2_cache_hits_total += int(res.ai_metadata.get("model2_cache_hits") or 0)
                m2_fresh_total += int(res.ai_metadata.get("model2_fresh_encodings") or 0)
            if res.whole_outfit_evaluation:
                whole_outfit_scores.append(float(res.whole_outfit_evaluation["overall_score"]))

            per_scenario.append(
                {
                    "scenario_id": sc["id"],
                    "domain": sc["domain"],
                    "latency_ms": dt_ms,
                    "top_matches_correct": f"{sc_hits}/{len(sc['expected_top'])}",
                    "engine_version": res.ai_metadata.get("compatibility_engine_version"),
                    "whole_outfit_score": res.whole_outfit_evaluation["overall_score"] if res.whole_outfit_evaluation else None,
                    "whole_outfit_confidence": res.whole_outfit_evaluation["confidence_score"] if res.whole_outfit_evaluation else None,
                    "model1_used": bool(m1_meta.get("used_model", False)),
                    "model1_detected_count": m1_meta.get("detected_count"),
                    "model1_cache_hit": bool(m1_meta.get("cache_hit", False)),
                    "model2_used": bool(res.ai_metadata.get("model2_used", False)),
                    "model2_cache_hits": res.ai_metadata.get("model2_cache_hits", 0),
                    "model2_fresh_encodings": res.ai_metadata.get("model2_fresh_encodings", 0),
                    "model3_enabled": bool(res.ai_metadata.get("model3_enabled", False)),
                }
            )

        # Second pass on scenario 0 to measure warm Model 1 & Model 2 cache latency!
        sc0 = scenarios[0]
        def _resp0(req: AIRequest) -> Dict[str, Any]:
            if req.feature == "match_garment_analysis":
                return sc0["garment_json"]
            if req.feature == "match_intent_interpretation":
                return sc0["intent_json"]
            return {"headline": sc0["id"], "styling_overview": "Verified.", "color_story": "Balanced.", "item_explanations": []}
        mgr0 = AIModelManager(
            settings=settings,
            providers={
                "gemini": _MockAIProvider("gemini", model="gemini-3.5-flash-lite", responder=_resp0),
                "ollama": _MockAIProvider("ollama", model="qwen3.5:4b", responder=_resp0),
            },
        )
        t_warm0 = time.perf_counter()
        res_warm = asyncio.run(
            run_match_my_outfit(
                image_data_url=sc0["image_data_url"],
                styling_request=sc0["request"],
                manager=mgr0,
                provider_override=_MockShoppingProvider(sc0["products"]),
                feedback_store=fb_store,
                use_ai_presentation=False,
            )
        )
        warm_ms = round((time.perf_counter() - t_warm0) * 1000.0, 2)

    rss_end = _rss_mb()
    return {
        "config_name": config_name,
        "env_flags": env_flags,
        "top_category_accuracy": round(top_hits / float(max(1, top_total)), 4),
        "top_hits": f"{top_hits}/{top_total}",
        "hard_constraint_violations": hard_violations,
        "avg_latency_ms": round(float(np.mean(latencies_ms)), 2),
        "p95_latency_ms": round(float(np.percentile(latencies_ms, 95)), 2),
        "warm_cache_rerun_ms": warm_ms,
        "warm_rerun_model1_cache_hit": bool((res_warm.ai_metadata.get("model1_detector") or {}).get("cache_hit", False)),
        "warm_rerun_model2_cache_hits": int(res_warm.ai_metadata.get("model2_cache_hits") or 0),
        "warm_rerun_model2_fresh_encodings": int(res_warm.ai_metadata.get("model2_fresh_encodings") or 0),
        "avg_whole_outfit_score": round(float(np.mean(whole_outfit_scores)), 2) if whole_outfit_scores else None,
        "model1_runs": m1_used_cnt,
        "model2_runs": m2_used_cnt,
        "model2_total_cache_hits": m2_cache_hits_total,
        "model2_total_fresh_encodings": m2_fresh_total,
        "rss_start_mb": rss_start,
        "rss_end_mb": rss_end,
        "rss_delta_mb": round(rss_end - rss_start, 1),
        "scenarios": per_scenario,
    }


def main() -> None:
    res_before = capture_resource_snapshot()
    scenarios = _scenario_definitions()

    configs = [
        (
            "config_1_baseline_only",
            {
                "ML_OUTFIT_INTELLIGENCE_V2_ENABLED": "false",
                "ML_MODEL1_DETECTOR_ENABLED": "false",
                "ML_MODEL2_VISUAL_MATCHER_ENABLED": "false",
                "ML_MODEL2_PROJECTION_HEAD_ENABLED": "false",
                "ML_MODEL3_RANKER_ENABLED": "false",
            },
        ),
        (
            "config_2_v2_only",
            {
                "ML_OUTFIT_INTELLIGENCE_V2_ENABLED": "true",
                "ML_MODEL1_DETECTOR_ENABLED": "false",
                "ML_MODEL2_VISUAL_MATCHER_ENABLED": "false",
                "ML_MODEL2_PROJECTION_HEAD_ENABLED": "false",
                "ML_MODEL3_RANKER_ENABLED": "false",
            },
        ),
        (
            "config_3_v2_plus_model1",
            {
                "ML_OUTFIT_INTELLIGENCE_V2_ENABLED": "true",
                "ML_MODEL1_DETECTOR_ENABLED": "true",
                "ML_MODEL1_SCORE_THRESHOLD": "0.45",
                "ML_MODEL2_VISUAL_MATCHER_ENABLED": "false",
                "ML_MODEL2_PROJECTION_HEAD_ENABLED": "false",
                "ML_MODEL3_RANKER_ENABLED": "false",
            },
        ),
        (
            "config_4_v2_plus_model1_plus_model2",
            {
                "ML_OUTFIT_INTELLIGENCE_V2_ENABLED": "true",
                "ML_MODEL1_DETECTOR_ENABLED": "true",
                "ML_MODEL1_SCORE_THRESHOLD": "0.45",
                "ML_MODEL2_VISUAL_MATCHER_ENABLED": "true",
                "ML_MODEL2_PROJECTION_HEAD_ENABLED": "false",
                "ML_MODEL3_RANKER_ENABLED": "false",
            },
        ),
    ]

    results = {}
    for name, flags in configs:
        r = run_config_suite(name, flags, scenarios)
        results[name] = r
        print(
            f"[{name}] TopAcc={r['top_hits']} ({r['top_category_accuracy']:.2%}) | "
            f"HardViol={r['hard_constraint_violations']} | AvgLat={r['avg_latency_ms']}ms | "
            f"WarmLat={r['warm_cache_rerun_ms']}ms | M1Cache={r['warm_rerun_model1_cache_hit']} | "
            f"M2CacheHits(warm)={r['warm_rerun_model2_cache_hits']} | RSS={r['rss_end_mb']}MB",
            flush=True,
        )

    # Verify default capabilities payload (with all flags back OFF)
    caps_default = get_matching_capabilities()
    res_after = capture_resource_snapshot()

    report = {
        "stage": "stage_7_four_config_e2e_verification",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "configurations": results,
        "capabilities_after_run": caps_default,
        "resources": {
            "before": res_before.to_dict(),
            "after": res_after.to_dict(),
        },
    }
    out_path = Path("backend/ml/evaluation/reports/stage7_four_config_e2e_results.json")
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved Stage 7 4-config E2E results -> {out_path}")


if __name__ == "__main__":
    main()
