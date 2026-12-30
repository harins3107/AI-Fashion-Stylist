"""
Stage 10 — Controlled Real-User Feedback Pilot, Integrity, Privacy & Quality Monitoring Tests.

Uses strictly isolated temporary feedback stores (`tempfile.TemporaryDirectory`) so
automated tests NEVER write into production `backend/output/matching/feedback.json`.
"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.ai.base import AIProvider, AIRequest, AIResponse
from backend.ai.model_manager import AIModelManager
from backend.app import create_app
from backend.core.config import Settings
from backend.matching.feedback_store import MatchFeedbackStore, SEVEN_COMPATIBILITY_DIMENSIONS
from backend.matching.quality_monitor import compute_quality_monitoring_report
from backend.ml.inference.ml_feature_flags import get_ml_feature_flags


class _StubAI(AIProvider):
    def __init__(self, name: str = "gemini") -> None:
        self.provider_name = name

    def is_configured(self) -> bool:
        return True

    def supports_images(self) -> bool:
        return True

    def get_model_name(self, *, has_image: bool = False, override: str | None = None) -> str:
        return override or "stub-model"

    def check_status(self) -> dict:
        return {"provider": self.provider_name, "ready": True, "model": "stub-model"}

    def generate(self, request: AIRequest) -> AIResponse:
        return AIResponse(
            ok=True,
            provider=self.provider_name,
            model="stub-model",
            content="{}",
            parsed_json={},
            fallback_used=False,
            latency_ms=1,
        )


def _complete_snapshot(*, domain: str = "indian", in_stock: bool = True, is_synthetic: bool = False) -> dict:
    snap = {dim: 82.0 for dim in SEVEN_COMPATIBILITY_DIMENSIONS}
    snap.update(
        {
            "is_synthetic": is_synthetic,
            "cultural_domain": domain,
            "in_stock": in_stock,
            "ranking_model_version": "outfit_intelligence_v2",
            "engine_config": {
                "active_engine": "outfit_intelligence_v2",
                "outfit_intelligence_v2_enabled": True,
                "model1_detector_enabled": False,
                "model2_visual_matcher_enabled": False,
                "model2_projection_head_enabled": False,
                "model3_ranker_enabled": False,
            },
        }
    )
    return snap


class TestStage10FeedbackPilotAndMonitoring(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.store_path = Path(self._tmp.name) / "feedback.json"
        self.fb_store = MatchFeedbackStore(storage_path=self.store_path)
        self.settings = Settings(
            gemini_api_key="test-key",
            gemini_model="gemini-3.5-flash-lite",
            ollama_model="qwen3.5:4b",
        )
        self.manager = AIModelManager(
            settings=self.settings,
            providers={"gemini": _StubAI("gemini"), "ollama": _StubAI("ollama")},
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_01_duplicate_and_accidental_submission_deduplication(self) -> None:
        # 1. Double-click 'like' -> deduplicates cleanly
        r1, dup1 = self.fb_store.record_feedback_with_status(
            session_id="sess-dup-1",
            user_id="user-1",
            product_id="amz_in_B0TEST0001",
            product_title="Ivory Chanderi Dupatta",
            target_category="dupatta",
            feedback_type="like",
            compatibility_score=88,
            feature_snapshot=_complete_snapshot(domain="indian"),
        )
        r2, dup2 = self.fb_store.record_feedback_with_status(
            session_id="sess-dup-1",
            user_id="user-1",
            product_id="amz_in_B0TEST0001",
            product_title="Ivory Chanderi Dupatta",
            target_category="dupatta",
            feedback_type="like",
            compatibility_score=88,
        )
        self.assertFalse(dup1)
        self.assertTrue(dup2)
        self.assertEqual(r1.feedback_id, r2.feedback_id)
        self.assertEqual(self.fb_store.get_summary()["total_feedback"], 1)

        # 2. Reject without reason then retry with reason -> updates in-place instead of duplicating
        _, dup_rej1 = self.fb_store.record_feedback_with_status(
            session_id="sess-dup-1",
            user_id="user-1",
            product_id="amz_in_B0TEST0002",
            product_title="Gold Jutti",
            target_category="footwear",
            feedback_type="reject_recommendation",
        )
        r_rej2, dup_rej2 = self.fb_store.record_feedback_with_status(
            session_id="sess-dup-1",
            user_id="user-1",
            product_id="amz_in_B0TEST0002",
            product_title="Gold Jutti",
            target_category="footwear",
            feedback_type="reject_recommendation",
            reason_note="Too flashy",
        )
        self.assertFalse(dup_rej1)
        self.assertTrue(dup_rej2)
        self.assertEqual(r_rej2.reason_note, "Too flashy")
        self.assertEqual(self.fb_store.get_summary()["total_feedback"], 2)

        # 3. Accidental double-click on request_alternatives with same next_offset deduplicates
        _, dup_alt1 = self.fb_store.record_feedback_with_status(
            session_id="sess-dup-1",
            user_id="user-1",
            product_id="amz_in_B0TEST0001",
            product_title="Ivory Chanderi Dupatta",
            target_category="dupatta",
            feedback_type="request_alternatives",
            metadata={"previous_offset": 0, "next_offset": 1},
        )
        _, dup_alt2 = self.fb_store.record_feedback_with_status(
            session_id="sess-dup-1",
            user_id="user-1",
            product_id="amz_in_B0TEST0001",
            product_title="Ivory Chanderi Dupatta",
            target_category="dupatta",
            feedback_type="request_alternatives",
            metadata={"previous_offset": 0, "next_offset": 1},
        )
        self.assertFalse(dup_alt1)
        self.assertTrue(dup_alt2)

    def test_02_invalid_events_and_passive_inferred_signals_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.fb_store.record_feedback(
                session_id="sess-inv",
                user_id="guest",
                product_id="p1",
                product_title="Test",
                target_category="footwear",
                feedback_type="passive_click",  # invalid
            )
        with self.assertRaises(ValueError):
            self.fb_store.record_feedback(
                session_id="sess-inv",
                user_id="guest",
                product_id="p1",
                product_title="Test",
                target_category="footwear",
                feedback_type="like",
                signal_type="inferred_click",  # passive signal forbidden
            )
        with self.assertRaises(ValueError):
            self.fb_store.record_feedback(
                session_id="",
                user_id="guest",
                product_id="p1",
                product_title="Test",
                target_category="footwear",
                feedback_type="like",
            )

    def test_03_test_and_synthetic_data_strictly_separated_from_genuine_metrics(self) -> None:
        # 1 genuine production event
        self.fb_store.record_feedback(
            session_id="sess-real-1",
            user_id="user-real-1",
            product_id="amz_in_B0REAL0001",
            product_title="Real Product",
            target_category="footwear",
            feedback_type="like",
            compatibility_score=91,
            feature_snapshot=_complete_snapshot(domain="indian"),
            data_environment="production",
        )
        # 1 test-environment event
        self.fb_store.record_feedback(
            session_id="sess-test-1",
            user_id="qa-user",
            product_id="amz_in_B0TEST9999",
            product_title="QA Test Product",
            target_category="footwear",
            feedback_type="dislike",
            feature_snapshot=_complete_snapshot(domain="western"),
            data_environment="test",
        )
        # 1 synthetic event
        self.fb_store.record_feedback(
            session_id="sess-syn-1",
            user_id="syn-user",
            product_id="syn-1",
            product_title="Synthetic Product",
            target_category="bags",
            feedback_type="like",
            feature_snapshot=_complete_snapshot(domain="western", is_synthetic=True),
            data_environment="production",
        )

        summary = self.fb_store.get_summary()
        self.assertEqual(summary["total_feedback"], 1)
        self.assertEqual(summary["excluded_non_production_events"], 2)

        mon = compute_quality_monitoring_report(self.fb_store)
        self.assertEqual(mon["sample_overview"]["genuine_feedback_events"], 1)
        self.assertEqual(mon["sample_overview"]["excluded_non_production_events"], 2)
        self.assertEqual(mon["sample_overview"]["sample_sufficiency"], "insufficient")
        self.assertEqual(mon["model3_promotion_gate"]["status"], "PROMOTION_BLOCKED")

    def test_04_missing_snapshot_and_unavailable_product_handled_gracefully(self) -> None:
        rec = self.fb_store.record_feedback(
            session_id="sess-edge-1",
            user_id="user-edge",
            product_id="prod-oos-1",
            product_title="Discontinued Beige Blazer",
            target_category="outerwear",
            feedback_type="fit_comfort_mismatch",
            reason_note="Sleeves too tight",
            feature_snapshot=None,
            metadata={"in_stock": False},
        )
        self.assertEqual(rec.snapshot_status, "missing")
        self.assertEqual(rec.product_availability_at_feedback, "out_of_stock")

        mon = compute_quality_monitoring_report(self.fb_store)
        self.assertEqual(mon["data_integrity_and_diversity"]["snapshot_completeness"]["missing"], 1)
        self.assertEqual(mon["data_integrity_and_diversity"]["product_availability_at_feedback"]["out_of_stock"], 1)

    def test_05_privacy_pii_redaction_guest_isolation_and_deletion_via_api(self) -> None:
        app = create_app(settings=self.settings, ai_manager=self.manager)
        with TestClient(app) as client:
            with patch("backend.api.matching.get_feedback_store", return_value=self.fb_store):
                # Guest session A submits feedback with accidental PII in reason & forbidden metadata
                r_post = client.post(
                    "/api/match/feedback",
                    json={
                        "session_id": "guest-sess-A",
                        "product_id": "amz_in_B0PRIV0001",
                        "product_title": "Beige Trousers",
                        "target_category": "bottoms",
                        "feedback_type": "reject_recommendation",
                        "reason_note": "Contact me at alice@example.com or 9876543210",
                        "metadata": {
                            "email": "alice@example.com",
                            "token": "Bearer secret123",
                            "image_data_url": "data:image/jpeg;base64,AAAA",
                            "occasion": "Work / Office",
                        },
                    },
                )
                self.assertEqual(r_post.status_code, 200)
                fb = r_post.json()["feedback"]
                self.assertNotIn("alice@example.com", fb["reason_note"])
                self.assertNotIn("9876543210", fb["reason_note"])
                self.assertIn("[redacted-email]", fb["reason_note"])
                self.assertNotIn("email", fb.get("metadata") or {})
                self.assertNotIn("token", fb.get("metadata") or {})
                self.assertNotIn("image_data_url", fb.get("metadata") or {})
                self.assertEqual((fb.get("metadata") or {}).get("occasion"), "Work / Office")
                self.assertIn("engine_config", fb)
                self.assertTrue(fb["engine_config"]["outfit_intelligence_v2_enabled"])
                self.assertFalse(fb["engine_config"]["model3_ranker_enabled"])

                # Guest WITHOUT session_id MUST NOT receive guest-sess-A's individual records!
                r_guest_all = client.get("/api/match/feedback")
                self.assertEqual(r_guest_all.status_code, 200)
                self.assertEqual(r_guest_all.json()["feedback"], [])

                # Guest WITH explicit session_id guest-sess-B sees nothing from guest-sess-A
                r_guest_b = client.get("/api/match/feedback?session_id=guest-sess-B")
                self.assertEqual(r_guest_b.json()["feedback"], [])

                # Guest WITH explicit session_id guest-sess-A sees their own record
                r_guest_a = client.get("/api/match/feedback?session_id=guest-sess-A")
                self.assertEqual(len(r_guest_a.json()["feedback"]), 1)

                # Quality monitor endpoint returns aggregated metrics ONLY (no user/session IDs!)
                r_mon = client.get("/api/match/quality-monitor")
                self.assertEqual(r_mon.status_code, 200)
                mon_text = r_mon.text
                self.assertNotIn("guest-sess-A", mon_text)
                self.assertNotIn("alice@example.com", mon_text)
                self.assertEqual(r_mon.json()["report"]["sample_overview"]["genuine_feedback_events"], 1)

                # Guest DELETE without session_id is rejected (400)
                r_del_bad = client.delete("/api/match/feedback")
                self.assertEqual(r_del_bad.status_code, 400)

                # Guest DELETE with their session_id succeeds and removes record
                r_del_ok = client.delete("/api/match/feedback?session_id=guest-sess-A")
                self.assertEqual(r_del_ok.status_code, 200)
                self.assertEqual(r_del_ok.json()["deleted_count"], 1)
                self.assertEqual(self.fb_store.get_summary()["total_feedback"], 0)

    def test_06_persistence_across_store_reload_and_model3_gate_hard_blocked(self) -> None:
        self.fb_store.record_feedback(
            session_id="sess-persist-1",
            user_id="user-persist-1",
            product_id="amz_in_B0PERS0001",
            product_title="Antique Gold Potli",
            target_category="bags",
            retailer_id="amazon_in",
            feedback_type="save_outfit",
            outfit_id="complete_outfit_1",
            compatibility_score=90,
            feature_snapshot=_complete_snapshot(domain="indian"),
            outfit_snapshot={"outfit_id": "complete_outfit_1", "overall_score": 90.0},
        )
        # Re-open a fresh MatchFeedbackStore pointing to the exact same file (simulates backend restart)
        reloaded_store = MatchFeedbackStore(storage_path=self.store_path)
        records = reloaded_store.list_feedback(user_id="user-persist-1", session_id="sess-persist-1")
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["outfit_id"], "complete_outfit_1")
        self.assertEqual(records[0]["snapshot_status"], "complete")

        # Even if env tries to turn on Model 3, promotion gate keeps it strictly False!
        with patch.dict(os.environ, {"ML_MODEL3_RANKER_ENABLED": "true"}):
            with patch("backend.ml.inference.ml_feature_flags.get_feedback_store", return_value=reloaded_store):
                flags = get_ml_feature_flags()
                self.assertFalse(flags.model3_ranker_enabled)
                self.assertTrue(flags.outfit_intelligence_v2_enabled)
                self.assertFalse(flags.model1_detector_enabled)
                self.assertFalse(flags.model2_visual_matcher_enabled)
                self.assertFalse(flags.model2_projection_head_enabled)

    def test_07_auth_security_rejects_invalid_bearer_and_isolates_authenticated_users(self) -> None:
        app = create_app(settings=self.settings, ai_manager=self.manager)
        fake_tokens = {
            "Bearer token-alice": {"id": "user-alice-uuid", "email": "alice@example.com"},
            "Bearer token-bob": {"id": "user-bob-uuid", "email": "bob@example.com"},
        }

        def _mock_validate(auth_header: str | None):
            return fake_tokens.get(auth_header or "")

        with TestClient(app) as client:
            with (
                patch("backend.api.matching.get_feedback_store", return_value=self.fb_store),
                patch("backend.api.matching.validate_supabase_token", side_effect=_mock_validate),
            ):
                # 1. Invalid/expired Bearer token MUST return HTTP 401 (never downgrade to guest!)
                r_bad_post = client.post(
                    "/api/match/feedback",
                    headers={"Authorization": "Bearer expired-or-forged"},
                    json={
                        "session_id": "sess-shared-1",
                        "product_id": "amz_in_B0AUTH0001",
                        "product_title": "Test Item",
                        "target_category": "footwear",
                        "feedback_type": "like",
                    },
                )
                self.assertEqual(r_bad_post.status_code, 401)
                self.assertEqual(
                    client.get("/api/match/feedback", headers={"Authorization": "Bearer expired-or-forged"}).status_code,
                    401,
                )
                self.assertEqual(
                    client.delete(
                        "/api/match/feedback?session_id=sess-shared-1",
                        headers={"Authorization": "Bearer expired-or-forged"},
                    ).status_code,
                    401,
                )

                # 2. Alice records feedback on sess-shared-1; client-supplied user_id in body is IGNORED
                r_alice = client.post(
                    "/api/match/feedback",
                    headers={"Authorization": "Bearer token-alice"},
                    json={
                        "session_id": "sess-shared-1",
                        "user_id": "user-bob-uuid",  # spoof attempt MUST be ignored!
                        "product_id": "amz_in_B0AUTH0001",
                        "product_title": "Gold Jutti",
                        "target_category": "footwear",
                        "feedback_type": "like",
                    },
                )
                self.assertEqual(r_alice.status_code, 200)
                self.assertEqual(r_alice.json()["feedback"]["user_id"], "user-alice-uuid")

                # 3. Bob CANNOT read or delete Alice's feedback even if Bob guesses sess-shared-1!
                r_bob_get = client.get(
                    "/api/match/feedback?session_id=sess-shared-1",
                    headers={"Authorization": "Bearer token-bob"},
                )
                self.assertEqual(r_bob_get.status_code, 200)
                self.assertEqual(r_bob_get.json()["feedback"], [])
                self.assertEqual(r_bob_get.json()["summary"]["total_feedback"], 0)

                r_bob_del = client.delete(
                    "/api/match/feedback?session_id=sess-shared-1",
                    headers={"Authorization": "Bearer token-bob"},
                )
                self.assertEqual(r_bob_del.status_code, 200)
                self.assertEqual(r_bob_del.json()["deleted_count"], 0)

                # 4. Guest CANNOT read or delete Alice's feedback even with sess-shared-1!
                r_guest_get = client.get("/api/match/feedback?session_id=sess-shared-1")
                self.assertEqual(r_guest_get.json()["feedback"], [])
                r_guest_del = client.delete("/api/match/feedback?session_id=sess-shared-1")
                self.assertEqual(r_guest_del.json()["deleted_count"], 0)

                # 5. Alice's record is STILL intact and Alice can read & delete it cleanly
                r_alice_get = client.get(
                    "/api/match/feedback?session_id=sess-shared-1",
                    headers={"Authorization": "Bearer token-alice"},
                )
                self.assertEqual(len(r_alice_get.json()["feedback"]), 1)
                r_alice_del = client.delete(
                    "/api/match/feedback?session_id=sess-shared-1",
                    headers={"Authorization": "Bearer token-alice"},
                )
                self.assertEqual(r_alice_del.json()["deleted_count"], 1)

    def test_08_storage_corruption_recovery_concurrent_writes_and_small_sample_suppression(self) -> None:
        import concurrent.futures

        # 1. Concurrent thread-safe submissions (12 unique events) -> zero lost writes
        def _submit(i: int):
            self.fb_store.record_feedback(
                session_id=f"sess-conc-{i % 3}",
                user_id=f"user-conc-{i % 4}",
                product_id=f"amz_in_B0CONC{i:04d}",
                product_title=f"Concurrent Product {i}",
                target_category="footwear" if i % 2 == 0 else "bags",
                feedback_type="like" if i % 3 != 0 else "dislike",
                compatibility_score=85 if i % 3 != 0 else 65,
                feature_snapshot=_complete_snapshot(domain="indian" if i % 2 == 0 else "western"),
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(_submit, range(12)))

        self.assertEqual(self.fb_store.get_summary()["total_feedback"], 12)
        self.assertTrue(self.fb_store.backup_path.exists())

        # 2. Simulate primary JSON corruption -> store quarantines corrupt file & recovers from .bak!
        self.store_path.write_text("{corrupt truncated json...", encoding="utf-8")
        recovered = self.fb_store.list_all_genuine_production_records()
        self.assertGreaterEqual(len(recovered), 11)  # .bak holds previous valid state (11 records)
        corrupt_files = list(self.store_path.parent.glob("feedback.json.corrupt.*"))
        self.assertGreaterEqual(len(corrupt_files), 1)
        health = self.fb_store.verify_storage_health()
        self.assertTrue(health["primary_json_valid"])
        self.assertTrue(health["atomic_replace_writes"])

        # 3. Verify small-sample percentage suppression (<10 events suppresses misleading percentages)
        small_store = MatchFeedbackStore(storage_path=Path(self._tmp.name) / "small_feedback.json")
        small_store.record_feedback(
            session_id="sess-small-1",
            user_id="user-small-1",
            product_id="p-small-1",
            product_title="Single Like Item",
            target_category="footwear",
            feedback_type="like",
            compatibility_score=90,
            feature_snapshot=_complete_snapshot(domain="western"),
        )
        small_mon = compute_quality_monitoring_report(small_store)
        self.assertTrue(small_mon["quality_rates"]["rates_suppressed_small_sample"])
        self.assertIsNone(small_mon["quality_rates"]["like_rate_pct"])
        self.assertIsNone(small_mon["quality_rates"]["like_to_dislike_ratio"])
        self.assertTrue(small_mon["by_cultural_domain"]["western"]["rate_suppressed_small_sample"])
        self.assertIsNone(small_mon["by_cultural_domain"]["western"]["positive_rate_pct"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
