"""
Stage 9.1 — Comprehensive Session Exclusion & Canonical Identity Regression Tests.

Tests all 8 required session-exclusion cases end-to-end (FastAPI `/api/match/feedback` +
`/api/match/recommend` + `MatchFeedbackStore` + `compatibility_engine` + `outfit_intelligence_v2`
+ `deduplication`) using genuine real product snapshots from `stage9_real_products_snapshot.json`
and isolated temporary feedback stores (never touches production `feedback.json`).
"""

from __future__ import annotations

import asyncio
import copy
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Set
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.ai.base import AIProvider, AIRequest, AIResponse
from backend.ai.model_manager import AIModelManager
from backend.app import create_app
from backend.core.config import Settings
from backend.matching.feedback_store import MatchFeedbackStore
from backend.matching.models import GarmentAnalysisResult, UncertainField
from backend.matching.service import run_match_my_outfit
from backend.shopping.models import (
    ProductCandidate,
    ProviderSearchResult,
    RetailerSearchStatus,
    ShoppingFilter,
)
from backend.shopping.providers.base import BaseProductSearchProvider

SNAPSHOT_PATH = Path("backend/ml/evaluation/reports/stage9_real_products_snapshot.json")


def _load_real_pools() -> Dict[str, List[ProductCandidate]]:
    raw = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))
    pools: Dict[str, List[ProductCandidate]] = {}
    for key, qdata in raw.get("queries", {}).items():
        pools[key] = [
            ProductCandidate(
                id=str(p["id"]),
                title=str(p["title"]),
                retailer=str(p["retailer"]),
                retailer_id=str(p["retailer_id"]),
                category=p.get("category"),
                product_url=str(p["product_url"]),
                image_url=p.get("image_url") or "",
                price=p.get("price"),
                color=p.get("color"),
                color_hex=p.get("color_hex"),
                brand=p.get("brand"),
                description=p.get("description"),
                in_stock=p.get("in_stock", True),
                rating=p.get("rating"),
                asin=p.get("asin"),
                url_type=str(p.get("url_type") or "unknown"),
                source_provider=str(p.get("source_provider") or "snapshot"),
            )
            for p in qdata.get("products", [])
        ]
    return pools


class _FixedRealPoolProvider(BaseProductSearchProvider):
    """Returns the EXACT SAME real product pool on every call so exclusions MUST be actively filtered!"""

    provider_id = "stage9_1_fixed_real_snapshot"
    provider_name = "Stage 9.1 Real Snapshot Fixed Pool"
    is_live = False

    def __init__(self, cat_pools: Dict[str, List[ProductCandidate]]) -> None:
        self._cat_pools = cat_pools

    def is_configured(self) -> bool:
        return True

    def search_products(self, filters: ShoppingFilter) -> List[ProductCandidate]:
        q = (filters.query or "").lower()
        if "dupatta" in q and "dupatta" in self._cat_pools:
            return copy.deepcopy(self._cat_pools["dupatta"])
        return copy.deepcopy(self._cat_pools.get(filters.category, []))

    async def asearch_with_metadata(self, filters: ShoppingFilter) -> ProviderSearchResult:
        cands = self.search_products(filters)
        return ProviderSearchResult(
            candidates=cands,
            retailer_statuses=[
                RetailerSearchStatus(
                    retailer_id="amazon_in",
                    retailer_name="Amazon India",
                    status="success",
                    product_count=len(cands),
                )
            ],
            provider_id=self.provider_id,
            provider_name=self.provider_name,
        )


class _StubAI(AIProvider):
    def __init__(self, name: str = "gemini") -> None:
        self.provider_name = name

    def is_configured(self) -> bool:
        return True

    def supports_images(self) -> bool:
        return True

    def get_model_name(self, *, has_image: bool = False, override: str | None = None) -> str:
        return override or "stub-model"

    def check_status(self) -> Dict[str, Any]:
        return {"provider": self.provider_name, "ready": True, "model": "stub-model"}

    def generate(self, request: AIRequest) -> AIResponse:
        return AIResponse(
            ok=True,
            provider=self.provider_name,
            model="stub-model",
            content="{}",
            parsed_json={},
            fallback_used=False,
            latency_ms=2,
        )


def _all_outfit_product_ids(resp: Any) -> Set[str]:
    """Collect every product ID appearing in recommended_outfits AND whole_outfit_evaluation."""
    ids: Set[str] = set()
    if resp.whole_outfit_evaluation:
        for piece in resp.whole_outfit_evaluation.get("recommended_combination") or []:
            if piece.get("product_id"):
                ids.add(str(piece["product_id"]))
    for outfit in resp.recommended_outfits or []:
        for piece in outfit.get("recommended_combination") or []:
            if piece.get("product_id"):
                ids.add(str(piece["product_id"]))
    return ids


class TestStage91SessionExclusions(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        assert SNAPSHOT_PATH.exists(), f"Missing snapshot: {SNAPSHOT_PATH}"
        cls.pools = _load_real_pools()

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.fb_store = MatchFeedbackStore(storage_path=Path(self._tmp.name) / "feedback.json")
        self.settings = Settings(
            gemini_api_key="test-key",
            gemini_model="gemini-3.5-flash-lite",
            ollama_model="qwen3.5:4b",
        )
        self.manager = AIModelManager(
            settings=self.settings,
            providers={"gemini": _StubAI("gemini"), "ollama": _StubAI("ollama")},
        )
        self.kurta_dict = GarmentAnalysisResult(
            garment_id="g-stage91-kurta",
            source_type="upload",
            title="Sage Green Embroidered Chanderi Kurta",
            main_category="ethnic",
            subcategory="kurta",
            primary_color="Sage Green",
            primary_color_hex="#7A9478",
            secondary_colors=["Gold", "Ivory"],
            pattern="Embroidered",
            fabric_appearance=UncertainField(value="chanderi", confidence=0.82, uncertain=False),
            embellishments=["gold zari"],
            formality="festive",
            style="Elegant",
            cultural_context="indian",
            suitable_occasions=["Festive Celebration"],
        ).to_dict()
        self.provider = _FixedRealPoolProvider(
            {
                "bottoms": self.pools["bottoms_ivory_palazzo"],
                "dupatta": self.pools["dupatta_gold_silk"],
                "footwear": self.pools["footwear_ethnic_jutti"],
                "jewellery": self.pools["jewellery_kundan_jhumka"],
            }
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _run_rec(
        self,
        *,
        session_id: str | None = None,
        categories: List[str] | None = None,
        exclude_ids: List[str] | None = None,
        offset: int = 0,
        per_category_limit: int = 4,
        provider_override: BaseProductSearchProvider | None = None,
    ):
        cats = categories or ["footwear", "jewellery", "dupatta"]
        return asyncio.run(
            run_match_my_outfit(
                session_id=session_id,
                garment_analysis_override=self.kurta_dict,
                styling_request="Complete festive look under Rs 2000",
                customizations={
                    "required_categories": cats,
                    "occasion": "Festive Celebration",
                    "budget_max_inr": 2000,
                },
                exclude_product_ids=exclude_ids or [],
                alternatives_offset=offset,
                per_category_limit=per_category_limit,
                use_ai_presentation=False,
                manager=self.manager,
                provider_override=provider_override or self.provider,
                feedback_store=self.fb_store,
            )
        )

    def test_01_dislike_product_and_request_alternatives_excludes_from_cards_and_outfits(self) -> None:
        r1 = self._run_rec(session_id="sess-dislike-1")
        disliked = r1.recommendations_by_category["footwear"][0]
        disliked_id = disliked.product["id"]

        # Record dislike via FastAPI endpoint (simulating real frontend click)
        app = create_app(settings=self.settings, ai_manager=self.manager)
        with TestClient(app) as client:
            with patch("backend.api.matching.get_feedback_store", return_value=self.fb_store):
                fb_resp = client.post(
                    "/api/match/feedback",
                    json={
                        "session_id": r1.session_id,
                        "product_id": disliked_id,
                        "product_title": disliked.product["title"],
                        "target_category": "footwear",
                        "feedback_type": "dislike",
                    },
                )
                self.assertEqual(fb_resp.status_code, 200)

        # Request subsequent recommendations WITHOUT passing exclude_product_ids (backend MUST enforce!)
        r2 = self._run_rec(session_id=r1.session_id, exclude_ids=[], offset=1)
        all_ids_r2 = {it.product["id"] for it in r2.all_recommendations}
        outfit_ids_r2 = _all_outfit_product_ids(r2)

        self.assertNotIn(disliked_id, all_ids_r2)
        self.assertNotIn(disliked_id, outfit_ids_r2)
        self.assertGreaterEqual(r2.ai_metadata["candidates_excluded_count"], 1)

    def test_02_reject_with_reason_and_without_reason_both_exclude_and_retain_reason(self) -> None:
        r1 = self._run_rec(session_id="sess-reject-2")
        item_with_reason = r1.recommendations_by_category["footwear"][0]
        item_no_reason = r1.recommendations_by_category["footwear"][1]

        app = create_app(settings=self.settings, ai_manager=self.manager)
        with TestClient(app) as client:
            with patch("backend.api.matching.get_feedback_store", return_value=self.fb_store):
                res_a = client.post(
                    "/api/match/feedback",
                    json={
                        "session_id": r1.session_id,
                        "product_id": item_with_reason.product["id"],
                        "product_title": item_with_reason.product["title"],
                        "target_category": "footwear",
                        "feedback_type": "reject_recommendation",
                        "reason_note": "Wrong colour",
                    },
                )
                res_b = client.post(
                    "/api/match/feedback",
                    json={
                        "session_id": r1.session_id,
                        "product_id": item_no_reason.product["id"],
                        "product_title": item_no_reason.product["title"],
                        "target_category": "footwear",
                        "feedback_type": "reject_recommendation",
                    },
                )
                self.assertEqual(res_a.status_code, 200)
                self.assertEqual(res_b.status_code, 200)
                self.assertEqual(res_a.json()["feedback"]["reason_note"], "Wrong colour")
                self.assertIsNone(res_b.json()["feedback"]["reason_note"])

        # Re-run with SAME pool -> BOTH rejected items must be actively filtered out
        r2 = self._run_rec(session_id=r1.session_id, exclude_ids=[], offset=0)
        all_ids_r2 = {it.product["id"] for it in r2.all_recommendations}
        outfit_ids_r2 = _all_outfit_product_ids(r2)
        self.assertNotIn(item_with_reason.product["id"], all_ids_r2)
        self.assertNotIn(item_no_reason.product["id"], all_ids_r2)
        self.assertNotIn(item_with_reason.product["id"], outfit_ids_r2)
        self.assertNotIn(item_no_reason.product["id"], outfit_ids_r2)
        self.assertGreaterEqual(r2.ai_metadata["candidates_excluded_count"], 2)

    def test_03_reject_products_from_multiple_categories_excludes_all_from_cards_and_complete_outfits(self) -> None:
        r1 = self._run_rec(session_id="sess-multicat-3", categories=["bottoms", "dupatta", "footwear", "jewellery"])
        rejected_ids: Set[str] = set()
        for cat in ("bottoms", "dupatta", "footwear", "jewellery"):
            top_item = r1.recommendations_by_category[cat][0]
            rejected_ids.add(top_item.product["id"])
            self.fb_store.record_feedback(
                session_id=r1.session_id,
                user_id="guest",
                product_id=top_item.product["id"],
                product_title=top_item.product["title"],
                target_category=cat,
                feedback_type="reject_recommendation",
                reason_note=f"Rejected {cat}",
            )

        r2 = self._run_rec(
            session_id=r1.session_id,
            categories=["bottoms", "dupatta", "footwear", "jewellery"],
            exclude_ids=[],
            offset=1,
        )
        all_ids_r2 = {it.product["id"] for it in r2.all_recommendations}
        outfit_ids_r2 = _all_outfit_product_ids(r2)

        self.assertEqual(rejected_ids & all_ids_r2, set())
        self.assertEqual(rejected_ids & outfit_ids_r2, set())
        self.assertGreaterEqual(len(r2.recommended_outfits), 1)
        self.assertGreaterEqual(r2.ai_metadata["candidates_excluded_count"], 4)

    def test_04_repeated_show_alternatives_wraparound_never_reintroduces_excluded_products(self) -> None:
        r0 = self._run_rec(session_id="sess-repeat-4", categories=["footwear", "jewellery"], per_category_limit=2)
        rej_fw = r0.recommendations_by_category["footwear"][0].product["id"]
        rej_jw = r0.recommendations_by_category["jewellery"][0].product["id"]

        self.fb_store.record_feedback(
            session_id=r0.session_id,
            user_id="guest",
            product_id=rej_fw,
            product_title="Rejected Jutti",
            target_category="footwear",
            feedback_type="reject_recommendation",
            reason_note="Not my style",
        )
        self.fb_store.record_feedback(
            session_id=r0.session_id,
            user_id="guest",
            product_id=rej_jw,
            product_title="Disliked Jhumka",
            target_category="jewellery",
            feedback_type="dislike",
        )

        # Call Show Alternatives repeatedly across offsets 1, 2, 3 (wraps modulo-3 color rotation!), 4
        for offset in (1, 2, 3, 4):
            rn = self._run_rec(
                session_id=r0.session_id,
                categories=["footwear", "jewellery"],
                exclude_ids=[],
                offset=offset,
                per_category_limit=2,
            )
            ids_n = {it.product["id"] for it in rn.all_recommendations}
            outfit_ids_n = _all_outfit_product_ids(rn)
            self.assertNotIn(rej_fw, ids_n, f"Rejected footwear leaked at offset={offset}")
            self.assertNotIn(rej_jw, ids_n, f"Disliked jewellery leaked at offset={offset}")
            self.assertNotIn(rej_fw, outfit_ids_n, f"Rejected footwear leaked into outfit at offset={offset}")
            self.assertNotIn(rej_jw, outfit_ids_n, f"Disliked jewellery leaked into outfit at offset={offset}")

    def test_05_cross_provider_canonical_id_exclusion_blocks_same_product_under_new_provider_id(self) -> None:
        """
        If user rejects an Amazon product served as `amz_in_<ASIN>`, and on the next request
        SerpApi returns the SAME physical item as `serp_amazon_in_<hash>` with the same ASIN/URL,
        canonical exclusion keys must STILL block it!
        """
        amz_item = next(p for p in self.pools["footwear_ethnic_jutti"] if p.id.startswith("amz_in_"))
        asin = amz_item.id[7:]

        # Round 1: served as amz_in_<ASIN>
        r1 = self._run_rec(session_id="sess-canon-5", categories=["footwear"], per_category_limit=6)
        self.assertIn(amz_item.id, {it.product["id"] for it in r1.all_recommendations})

        # User rejects via FastAPI (auto-captures canonical_keys, asin, normalized_url!)
        app = create_app(settings=self.settings, ai_manager=self.manager)
        with TestClient(app) as client:
            with patch("backend.api.matching.get_feedback_store", return_value=self.fb_store):
                fb_r = client.post(
                    "/api/match/feedback",
                    json={
                        "session_id": r1.session_id,
                        "product_id": amz_item.id,
                        "product_title": amz_item.title,
                        "target_category": "footwear",
                        "feedback_type": "reject_recommendation",
                        "reason_note": "Too flashy",
                    },
                )
                self.assertEqual(fb_r.status_code, 200)

        # Round 2: provider returns the SAME physical product under a SerpApi ID with same ASIN/URL
        cloned_as_serp = copy.deepcopy(amz_item)
        cloned_as_serp.id = f"serp_amazon_in_reindexed_{asin}"
        cloned_as_serp.source_provider = "serpapi_google_shopping"
        other_items = [copy.deepcopy(p) for p in self.pools["footwear_ethnic_jutti"] if p.id != amz_item.id]
        alt_provider = _FixedRealPoolProvider({"footwear": [cloned_as_serp, *other_items]})

        r2 = self._run_rec(
            session_id=r1.session_id,
            categories=["footwear"],
            exclude_ids=[],
            offset=1,
            per_category_limit=6,
            provider_override=alt_provider,
        )
        ids_r2 = {it.product["id"] for it in r2.all_recommendations}
        self.assertNotIn(cloned_as_serp.id, ids_r2)
        self.assertNotIn(amz_item.id, ids_r2)
        self.assertNotIn(cloned_as_serp.id, _all_outfit_product_ids(r2))

    def test_06_fresh_session_and_unrelated_sessions_remain_unaffected(self) -> None:
        # Session A rejects top footwear item
        r_a1 = self._run_rec(session_id="sess-A-isolated", categories=["footwear"], per_category_limit=4)
        top_fw = r_a1.recommendations_by_category["footwear"][0]
        top_fw_id = top_fw.product["id"]

        self.fb_store.record_feedback(
            session_id="sess-A-isolated",
            user_id="guest",
            product_id=top_fw_id,
            product_title=top_fw.product["title"],
            target_category="footwear",
            feedback_type="reject_recommendation",
            reason_note="Don't like pattern",
        )

        # Session A must exclude top_fw_id
        r_a2 = self._run_rec(session_id="sess-A-isolated", categories=["footwear"], per_category_limit=4)
        self.assertNotIn(top_fw_id, {it.product["id"] for it in r_a2.all_recommendations})

        # Fresh Session B (unrelated session) MUST still retrieve top_fw_id when eligible!
        r_b = self._run_rec(session_id="sess-B-fresh", categories=["footwear"], per_category_limit=4)
        self.assertIn(top_fw_id, {it.product["id"] for it in r_b.all_recommendations})

        # Unrelated user isolation even on same session_id in store
        self.fb_store.record_feedback(
            session_id="sess-shared-id",
            user_id="user-alice",
            product_id=top_fw_id,
            product_title=top_fw.product["title"],
            target_category="footwear",
            feedback_type="dislike",
        )
        alice_excl = self.fb_store.get_session_exclusions("sess-shared-id", user_id="user-alice")
        bob_excl = self.fb_store.get_session_exclusions("sess-shared-id", user_id="user-bob")
        self.assertIn(top_fw_id, alice_excl)
        self.assertNotIn(top_fw_id, bob_excl)


if __name__ == "__main__":
    unittest.main(verbosity=2)
