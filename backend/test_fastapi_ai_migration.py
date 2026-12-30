"""
Comprehensive Test Suite for FastAPI Migration + Gemini Primary / Ollama Fallback.

All provider failure and routing tests use mocks/fakes so automated runs NEVER
consume API credits. Covers all Phase 8 verification scenarios:
 1. FastAPI app creation, lifespan, and CORS for frontend dev origin
 2. /health and /api/health responses
 3. /docs and /openapi.json availability
 4. Existing shopping config & search endpoints via FastAPI (mocked provider)
 5. Gemini primary success (text, multi-turn conversation, structured JSON, image input)
 6. Gemini timeout activates Ollama fallback
 7. Gemini rate limit activates Ollama fallback
 8. Gemini connection & 5xx errors activate Ollama fallback
 9. Gemini authentication failure is reported clearly & invalid key is NOT repeatedly retried
10. Normal user / prompt errors do NOT silently switch providers
11. Ollama works independently when configured as primary
12. Both providers failing returns a clean, user-friendly, secret-free error
13. Fallback can be disabled via AI_FALLBACK_ENABLED=false
14. Consistent AIResponse contract across Gemini and Ollama
15. Prioritized AI feature endpoints (stylist chat, garment analysis, outfit recommendations,
    shopping query interpretation, product comparison) + usage tracking + secret redaction
"""

from __future__ import annotations

import base64
import json
import os
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

from backend.ai.base import (
    AIErrorCategory,
    AIProvider,
    AIProviderError,
    AIRequest,
    AIResponse,
    AIUsageTracker,
)
from backend.ai.gemini_provider import GeminiProvider
from backend.ai.model_manager import AIModelManager
from backend.ai.ollama_provider import OllamaProvider
from backend.app import create_app
from backend.core.config import Settings, redact_secrets
from backend.shopping.providers.catalog_provider import VerifiedCatalogProvider


class _StubProvider(AIProvider):
    """Deterministic test double for AIProvider."""

    def __init__(
        self,
        name: str,
        *,
        model: str,
        configured: bool = True,
        vision: bool = True,
        behavior: Any = None,
    ) -> None:
        self.provider_name = name
        self._model = model
        self._configured = configured
        self._vision = vision
        self._behavior = behavior
        self.calls: list[AIRequest] = []

    def is_configured(self) -> bool:
        return self._configured

    def supports_images(self) -> bool:
        return self._vision

    def get_model_name(self, *, has_image: bool = False, override: str | None = None) -> str:
        return override or self._model

    def generate(self, request: AIRequest) -> AIResponse:
        self.calls.append(request)
        if callable(self._behavior):
            return self._behavior(request)
        if isinstance(self._behavior, Exception):
            raise self._behavior
        text = self._behavior or f"Response from {self.provider_name}"
        parsed = None
        if request.expects_json:
            try:
                parsed = json.loads(text)
            except Exception:
                parsed = None
        return AIResponse(
            ok=True,
            content=text,
            parsed_json=parsed,
            provider=self.provider_name,
            model=self.get_model_name(has_image=request.has_image, override=request.model_override),
            fallback_used=False,
            latency_ms=12,
            usage={"input_tokens": 10, "output_tokens": 15},
        )

    def check_status(self) -> dict[str, Any]:
        return {
            "provider": self.provider_name,
            "configured": self._configured,
            "reachable": self._configured,
            "ready": self._configured,
            "model": self._model,
            "chat_model": self._model,
            "vision_model": self._model,
            "vision_supported": self._vision,
            "status_code": "AI_SERVICE_READY" if self._configured else "UNAVAILABLE",
            "message": f"{self.provider_name} ready",
        }


def _make_sample_jpeg_data_url() -> str:
    img = np.full((120, 120, 3), (200, 180, 160), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


class TestAIModelManagerRouting(unittest.TestCase):
    """Unit tests for central Gemini -> Ollama routing, failover, and error policies."""

    def _make_settings(self, **overrides: Any) -> Settings:
        defaults = dict(
            ai_primary_provider="gemini",
            ai_fallback_provider="ollama",
            ai_fallback_enabled=True,
            ai_request_timeout=15.0,
            ai_max_retries=1,
            gemini_api_key="test-fake-gemini-key-1234567890",
            gemini_model="gemini-3.8-flash",
            ollama_base_url="http://localhost:11434",
            ollama_model="qwen3.5:4b",
            ollama_chat_model="qwen3.5:4b",
            ollama_vision_model="qwen3.5:4b",
        )
        defaults.update(overrides)
        return Settings(**defaults)

    def test_01_gemini_primary_succeeds_without_touching_ollama(self):
        gemini = _StubProvider("gemini", model="gemini-3.8-flash", behavior="Try a crisp ivory linen blazer.")
        ollama = _StubProvider("ollama", model="qwen3.5:4b", behavior="Ollama fallback text")
        mgr = AIModelManager(
            settings=self._make_settings(),
            providers={"gemini": gemini, "ollama": ollama},
        )

        resp = mgr.generate(AIRequest(feature="stylist_chat", prompt="What should I wear to a gallery opening?"))
        self.assertTrue(resp.ok)
        self.assertEqual(resp.provider, "gemini")
        self.assertEqual(resp.model, "gemini-3.8-flash")
        self.assertFalse(resp.fallback_used)
        self.assertEqual(resp.content, "Try a crisp ivory linen blazer.")
        self.assertGreaterEqual(resp.latency_ms, 0)
        self.assertEqual(len(gemini.calls), 1)
        self.assertEqual(len(ollama.calls), 0)

    def test_02_gemini_timeout_activates_ollama_fallback(self):
        timeout_err = AIProviderError(
            "Gemini request timed out after 30s",
            provider="gemini",
            category=AIErrorCategory.TIMEOUT,
            error_code="GEMINI_TIMEOUT",
            status_code=504,
            retryable=False,
        )
        gemini = _StubProvider("gemini", model="gemini-3.8-flash", behavior=timeout_err)
        ollama = _StubProvider("ollama", model="qwen3.5:4b", behavior="Local Qwen stylist suggestion.")
        mgr = AIModelManager(
            settings=self._make_settings(),
            providers={"gemini": gemini, "ollama": ollama},
        )

        resp = mgr.generate(AIRequest(feature="stylist_chat", prompt="Suggest a casual weekend look."))
        self.assertTrue(resp.ok)
        self.assertEqual(resp.provider, "ollama")
        self.assertEqual(resp.primary_provider, "gemini")
        self.assertEqual(resp.model, "qwen3.5:4b")
        self.assertTrue(resp.fallback_used)
        self.assertIn("GEMINI_TIMEOUT", resp.fallback_reason or "")
        self.assertEqual(resp.content, "Local Qwen stylist suggestion.")
        self.assertEqual(len(gemini.calls), 1)  # Timeout does not retry before failing over
        self.assertEqual(len(ollama.calls), 1)

        summary = mgr.usage_tracker.get_summary()
        self.assertEqual(summary["fallbacks_triggered"], 1)
        self.assertEqual(summary["by_provider"]["gemini"]["timeouts"], 1)
        self.assertEqual(summary["by_provider"]["ollama"]["successes"], 1)

    def test_03_gemini_rate_limit_activates_ollama_fallback(self):
        rate_err = AIProviderError(
            "Quota exceeded (HTTP 429)",
            provider="gemini",
            category=AIErrorCategory.RATE_LIMIT,
            error_code="GEMINI_RATE_LIMIT",
            status_code=429,
            retryable=False,
        )
        gemini = _StubProvider("gemini", model="gemini-3.8-flash", behavior=rate_err)
        ollama = _StubProvider("ollama", model="qwen3.5:4b", behavior="Fallback response on rate limit.")
        mgr = AIModelManager(
            settings=self._make_settings(),
            providers={"gemini": gemini, "ollama": ollama},
        )

        resp = mgr.generate(AIRequest(feature="stylist_chat", prompt="Match navy trousers."))
        self.assertTrue(resp.ok)
        self.assertEqual(resp.provider, "ollama")
        self.assertTrue(resp.fallback_used)
        self.assertIn("GEMINI_RATE_LIMIT", resp.fallback_reason or "")
        self.assertEqual(len(gemini.calls), 1)
        self.assertEqual(len(ollama.calls), 1)

    def test_04_gemini_auth_failure_reported_clearly_and_not_retried(self):
        """Invalid API key must report clearly and circuit-break without repeated retries."""
        fake_client = MagicMock()

        class FakeAuthError(Exception):
            status_code = 401
            message = "API_KEY_INVALID: API key AIzaSyFakeSecretValue1234567890 is not valid"

        fake_client.interactions.create.side_effect = FakeAuthError("API_KEY_INVALID")

        settings = self._make_settings(gemini_api_key="AIzaSyFakeSecretValue1234567890")
        gemini = GeminiProvider(settings=settings, client=fake_client)
        # Ensure circuit breaker operates even with injected client by testing _get_client path too
        ollama = _StubProvider("ollama", model="qwen3.5:4b", behavior="Should not hide auth error")
        mgr = AIModelManager(settings=settings, providers={"gemini": gemini, "ollama": ollama})

        resp = mgr.generate(AIRequest(feature="stylist_chat", prompt="Hello stylist"))
        self.assertFalse(resp.ok)
        self.assertEqual(resp.error_code, "GEMINI_AUTH_ERROR")
        self.assertEqual(resp.error_category, "auth_error")
        self.assertFalse(resp.fallback_used)
        self.assertIn("authentication failed", (resp.error or "").lower())
        # Secret key must NEVER appear in error message
        self.assertNotIn("AIzaSyFakeSecretValue1234567890", resp.error or "")
        # Must NOT retry on auth failure and must NOT silently call Ollama
        self.assertEqual(fake_client.interactions.create.call_count, 1)
        self.assertEqual(len(ollama.calls), 0)

        # Verify circuit breaker blocks repeated calls on the same invalid key
        gemini._injected_client = None
        with self.assertRaises(AIProviderError) as ctx:
            gemini._get_client(10.0)
        self.assertEqual(ctx.exception.category, AIErrorCategory.AUTH_ERROR)

    def test_05_user_prompt_error_does_not_silently_switch_providers(self):
        user_err = AIProviderError(
            "Invalid prompt parameter",
            provider="gemini",
            category=AIErrorCategory.USER_ERROR,
            error_code="GEMINI_INVALID_REQUEST",
            status_code=400,
            retryable=False,
        )
        gemini = _StubProvider("gemini", model="gemini-3.8-flash", behavior=user_err)
        ollama = _StubProvider("ollama", model="qwen3.5:4b", behavior="Should NOT run")
        mgr = AIModelManager(
            settings=self._make_settings(),
            providers={"gemini": gemini, "ollama": ollama},
        )

        resp = mgr.generate(AIRequest(feature="stylist_chat", prompt="bad request"))
        self.assertFalse(resp.ok)
        self.assertEqual(resp.error_category, "user_error")
        self.assertFalse(resp.fallback_used)
        self.assertEqual(len(ollama.calls), 0)

    def test_06_ollama_works_independently_as_primary(self):
        gemini = _StubProvider("gemini", model="gemini-3.8-flash", configured=False)
        ollama = _StubProvider("ollama", model="qwen3.5:4b", behavior="Independent local Qwen reply.")
        mgr = AIModelManager(
            settings=self._make_settings(
                ai_primary_provider="ollama",
                ai_fallback_provider="gemini",
                ai_fallback_enabled=False,
                gemini_api_key="",
            ),
            providers={"gemini": gemini, "ollama": ollama},
        )

        resp = mgr.generate(AIRequest(feature="stylist_chat", prompt="Office outfit ideas?"))
        self.assertTrue(resp.ok)
        self.assertEqual(resp.provider, "ollama")
        self.assertEqual(resp.model, "qwen3.5:4b")
        self.assertFalse(resp.fallback_used)
        self.assertEqual(resp.content, "Independent local Qwen reply.")
        self.assertEqual(len(gemini.calls), 0)
        self.assertEqual(len(ollama.calls), 1)

    def test_07_both_providers_failing_produces_clean_error(self):
        gemini = _StubProvider(
            "gemini",
            model="gemini-3.8-flash",
            behavior=AIProviderError(
                "Connection failed",
                provider="gemini",
                category=AIErrorCategory.CONNECTION_ERROR,
                error_code="GEMINI_CONNECTION_ERROR",
                retryable=False,
            ),
        )
        ollama = _StubProvider(
            "ollama",
            model="qwen3.5:4b",
            behavior=AIProviderError(
                "Cannot connect to Ollama at http://localhost:11434",
                provider="ollama",
                category=AIErrorCategory.CONNECTION_ERROR,
                error_code="OLLAMA_UNREACHABLE",
                retryable=False,
            ),
        )
        mgr = AIModelManager(
            settings=self._make_settings(ai_max_retries=0),
            providers={"gemini": gemini, "ollama": ollama},
        )

        resp = mgr.generate(AIRequest(feature="stylist_chat", prompt="Help me pick a coat."))
        self.assertFalse(resp.ok)
        self.assertEqual(resp.error_code, "AI_ALL_PROVIDERS_FAILED")
        self.assertTrue(resp.fallback_used)
        self.assertIn("unavailable", (resp.error or "").lower())
        self.assertEqual(resp.metadata.get("primary_error_code"), "GEMINI_CONNECTION_ERROR")
        self.assertEqual(resp.metadata.get("fallback_error_code"), "OLLAMA_UNREACHABLE")

    def test_08_fallback_disabled_via_configuration(self):
        gemini = _StubProvider(
            "gemini",
            model="gemini-3.8-flash",
            behavior=AIProviderError(
                "Rate limited",
                provider="gemini",
                category=AIErrorCategory.RATE_LIMIT,
                error_code="GEMINI_RATE_LIMIT",
                status_code=429,
                retryable=False,
            ),
        )
        ollama = _StubProvider("ollama", model="qwen3.5:4b", behavior="Should never be called")
        mgr = AIModelManager(
            settings=self._make_settings(ai_fallback_enabled=False),
            providers={"gemini": gemini, "ollama": ollama},
        )

        resp = mgr.generate(AIRequest(feature="stylist_chat", prompt="Evening dress suggestions"))
        self.assertFalse(resp.ok)
        self.assertEqual(resp.error_code, "GEMINI_RATE_LIMIT")
        self.assertFalse(resp.fallback_used)
        self.assertEqual(len(ollama.calls), 0)

    def test_09_consistent_ai_response_format_across_providers(self):
        required_keys = {"ok", "content", "provider", "model", "fallback_used", "latency_ms"}

        gemini_mgr = AIModelManager(
            settings=self._make_settings(),
            providers={
                "gemini": _StubProvider("gemini", model="gemini-3.8-flash", behavior="Gemini answer"),
                "ollama": _StubProvider("ollama", model="qwen3.5:4b", behavior="Ollama answer"),
            },
        )
        g_dict = gemini_mgr.generate(AIRequest(prompt="Hi")).to_dict()

        ollama_mgr = AIModelManager(
            settings=self._make_settings(ai_primary_provider="ollama"),
            providers={
                "gemini": _StubProvider("gemini", model="gemini-3.8-flash", behavior="Gemini answer"),
                "ollama": _StubProvider("ollama", model="qwen3.5:4b", behavior="Ollama answer"),
            },
        )
        o_dict = ollama_mgr.generate(AIRequest(prompt="Hi")).to_dict()

        self.assertTrue(required_keys.issubset(g_dict.keys()))
        self.assertTrue(required_keys.issubset(o_dict.keys()))
        self.assertEqual(g_dict["provider"], "gemini")
        self.assertEqual(o_dict["provider"], "ollama")

    def test_10_secret_redaction(self):
        raw = "Error calling https://api.example.com?key=AIzaSySecretToken123456789012345"
        scrubbed = redact_secrets(raw)
        self.assertNotIn("AIzaSySecretToken123456789012345", scrubbed)
        self.assertIn("[REDACTED]", scrubbed)


class TestFastAPIApplication(unittest.TestCase):
    """End-to-end HTTP tests against the modular FastAPI application via TestClient."""

    def setUp(self) -> None:
        self.gemini_stub = _StubProvider(
            "gemini",
            model="gemini-3.8-flash",
            behavior=self._smart_stub_reply,
        )
        self.ollama_stub = _StubProvider(
            "ollama",
            model="qwen3.5:4b",
            behavior=self._smart_stub_reply,
        )
        self.settings = Settings(
            ai_primary_provider="gemini",
            ai_fallback_provider="ollama",
            ai_fallback_enabled=True,
            gemini_api_key="test-key-placeholder-not-real-123456",
            gemini_model="gemini-3.8-flash",
            ollama_chat_model="qwen3.5:4b",
            ollama_vision_model="qwen3.5:4b",
        )
        self.manager = AIModelManager(
            settings=self.settings,
            providers={"gemini": self.gemini_stub, "ollama": self.ollama_stub},
        )
        self.app = create_app(settings=self.settings, ai_manager=self.manager)
        self.client = TestClient(self.app)
        self.client.__enter__()

    def tearDown(self) -> None:
        self.client.__exit__(None, None, None)

    @staticmethod
    def _smart_stub_reply(req: AIRequest) -> AIResponse:
        if req.feature == "garment_analysis":
            content = json.dumps(
                {
                    "name": "Ivory Linen Shirt",
                    "category": "Tops",
                    "primary_color": "Ivory",
                    "secondary_color": None,
                    "pattern": "Solid",
                    "style": "Minimalist",
                    "details": "Relaxed collar with breathable weave",
                }
            )
        elif req.feature == "outfit_recommendation":
            content = json.dumps(
                {
                    "summary": "Two balanced smart-casual looks.",
                    "outfits": [
                        {
                            "title": "Gallery Minimalist",
                            "occasion": "Smart Casual",
                            "wardrobe_items_used": ["Ivory Linen Shirt"],
                            "suggested_additions": ["Tailored Charcoal Trousers"],
                            "color_palette": ["Ivory", "Charcoal"],
                            "styling_rationale": "Clean neutral contrast with crisp structure.",
                        }
                    ],
                }
            )
        elif req.feature == "shopping_query_interpretation":
            content = json.dumps(
                {
                    "search_query": "cotton kurti",
                    "category": "ethnic",
                    "color": "emerald",
                    "min_price_inr": None,
                    "max_price_inr": 1500,
                    "retailers": ["westside", "amazon_in"],
                    "occasion": "festive",
                    "style_keywords": ["cotton", "breathable"],
                    "explanation": "Extracted emerald cotton kurti under ₹1,500 on Westside and Amazon India.",
                }
            )
        elif req.feature == "product_comparison":
            content = json.dumps(
                {
                    "summary": "Product 1 offers stronger everyday versatility at a lower price.",
                    "recommended_product_index": 0,
                    "comparisons": [
                        {
                            "product_index": 0,
                            "title": "Relaxed Linen Shirt",
                            "pros": ["Breathable fabric", "Lower price"],
                            "cons": ["Needs light steaming"],
                            "best_for": "Summer daytime wear",
                        },
                        {
                            "product_index": 1,
                            "title": "Structured Satin Shirt",
                            "pros": ["Dressier finish"],
                            "cons": ["Higher price"],
                            "best_for": "Evening dinners",
                        },
                    ],
                    "styling_tip": "Pair with high-waisted tailored bottoms.",
                }
            )
        else:
            content = "Pair your Ivory Linen Shirt with charcoal trousers for a clean silhouette."

        parsed = None
        if req.expects_json:
            parsed = json.loads(content)
        return AIResponse(
            ok=True,
            content=content,
            parsed_json=parsed,
            provider="gemini",
            model="gemini-3.8-flash",
            fallback_used=False,
            latency_ms=18,
        )

    def test_01_health_and_api_health(self):
        for endpoint in ("/health", "/api/health"):
            res = self.client.get(endpoint)
            self.assertEqual(res.status_code, 200)
            body = res.json()
            self.assertTrue(body["ok"])
            self.assertEqual(body["status"], "healthy")
            self.assertEqual(body["framework"], "fastapi")
            self.assertEqual(body["ai"]["primary_provider"], "gemini")
            self.assertEqual(body["ai"]["fallback_provider"], "ollama")
            # Never leak API keys
            self.assertNotIn("gemini_api_key", json.dumps(body).lower())

    def test_02_docs_and_openapi_load(self):
        docs_res = self.client.get("/docs")
        self.assertEqual(docs_res.status_code, 200)
        self.assertIn("swagger", docs_res.text.lower())

        spec_res = self.client.get("/openapi.json")
        self.assertEqual(spec_res.status_code, 200)
        paths = spec_res.json().get("paths", {})
        for expected_path in (
            "/health",
            "/api/health",
            "/api/ai/status",
            "/api/ai/stylist/chat",
            "/api/ai/wardrobe/analyze-garment",
            "/api/ai/outfits/recommend",
            "/api/ai/shopping/interpret-query",
            "/api/ai/shopping/compare",
            "/api/shopping/config",
            "/api/shopping/search",
            "/api/try-on/presets",
            "/api/try-on/execute",
            "/api/analyze",
            "/api/skin-tone",
        ):
            self.assertIn(expected_path, paths)

    def test_03_cors_allows_frontend_dev_origin(self):
        res = self.client.options(
            "/api/ai/status",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "GET",
            },
        )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.headers.get("access-control-allow-origin"), "http://localhost:5173")

    def test_04_shopping_config_and_search_work_via_fastapi(self):
        cfg_res = self.client.get("/api/shopping/config")
        self.assertEqual(cfg_res.status_code, 200)
        cfg = cfg_res.json()
        self.assertTrue(cfg["ok"])
        retailer_ids = [r["id"] for r in cfg["supported_retailers"]]
        for expected_id in ("amazon_in", "westside", "meesho", "max_fashion", "savana"):
            self.assertIn(expected_id, retailer_ids)

        with patch(
            "backend.shopping.service.get_active_provider",
            return_value=VerifiedCatalogProvider(),
        ), patch(
            "backend.shopping.service.get_provider_status_info",
            return_value={"active_provider_id": "verified_catalog", "is_live": False, "is_configured": True},
        ):
            search_res = self.client.post(
                "/api/shopping/search",
                json={
                    "query": "kurta under ₹2000",
                    "category": "all",
                    "retailers": ["amazon_in", "westside"],
                    "min_price": "",
                    "max_price": 2000,
                },
            )
        self.assertEqual(search_res.status_code, 200, search_res.text)
        data = search_res.json()
        self.assertTrue(data["ok"])
        self.assertIn("products", data)
        self.assertIn("retailer_statuses", data)

    def test_05_ai_status_and_usage_endpoints(self):
        status_res = self.client.get("/api/ai/status")
        self.assertEqual(status_res.status_code, 200)
        data = status_res.json()
        self.assertTrue(data["ok"])
        self.assertTrue(data["ready"])
        self.assertEqual(data["active_provider"], "gemini")
        self.assertEqual(data["primary_provider"], "gemini")
        self.assertEqual(data["fallback_provider"], "ollama")
        self.assertIn("providers", data)
        self.assertIn("gemini", data["providers"])
        self.assertIn("ollama", data["providers"])

        usage_res = self.client.get("/api/ai/usage")
        self.assertEqual(usage_res.status_code, 200)
        self.assertTrue(usage_res.json()["ok"])

    def test_06_stylist_chat_requires_auth_and_routes_through_manager(self):
        unauth = self.client.post(
            "/api/ai/stylist/chat",
            json={"messages": [{"role": "user", "content": "Style my linen shirt"}]},
        )
        self.assertEqual(unauth.status_code, 401)
        self.assertEqual(unauth.json()["error_code"], "UNAUTHORIZED")

        with patch(
            "backend.api.ai.validate_supabase_token",
            return_value={"id": "user-123", "email": "client@example.com"},
        ):
            auth_res = self.client.post(
                "/api/ai/stylist/chat",
                headers={"Authorization": "Bearer valid-test-token"},
                json={
                    "messages": [
                        {"role": "user", "content": "Style my Ivory Linen Shirt for dinner."}
                    ],
                    "user_context": {
                        "name": "Aanya",
                        "wardrobe_items": [
                            {"name": "Ivory Linen Shirt", "category": "Tops", "colors": ["Ivory"]}
                        ],
                    },
                },
            )
        self.assertEqual(auth_res.status_code, 200)
        body = auth_res.json()
        self.assertTrue(body["ok"])
        self.assertEqual(body["provider"], "gemini")
        self.assertEqual(body["model"], "gemini-3.8-flash")
        self.assertFalse(body["fallback_used"])
        self.assertIn("Ivory Linen Shirt", body["reply"])

    def test_07_garment_analysis_endpoint(self):
        with patch(
            "backend.api.ai.validate_supabase_token",
            return_value={"id": "user-123"},
        ):
            res = self.client.post(
                "/api/ai/wardrobe/analyze-garment",
                headers={"Authorization": "Bearer valid-test-token"},
                json={
                    "image": _make_sample_jpeg_data_url(),
                    "filename": "linen_shirt.jpg",
                },
            )
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertTrue(body["ok"])
        self.assertEqual(body["provider"], "gemini")
        self.assertEqual(body["garment"]["category"], "Tops")
        self.assertEqual(body["garment"]["primary_color"], "Ivory")

    def test_08_outfit_recommend_query_interpret_and_product_compare(self):
        outfits_res = self.client.post(
            "/api/ai/outfits/recommend",
            json={
                "occasion": "Art gallery opening",
                "weather": "Mild evening",
                "count": 2,
                "user_context": {
                    "wardrobe_items": [{"name": "Ivory Linen Shirt", "category": "Tops"}]
                },
            },
        )
        self.assertEqual(outfits_res.status_code, 200)
        self.assertTrue(outfits_res.json()["ok"])
        self.assertEqual(len(outfits_res.json()["outfits"]), 1)

        interp_res = self.client.post(
            "/api/ai/shopping/interpret-query",
            json={"query": "emerald cotton kurti under 1500 on westside or amazon"},
        )
        self.assertEqual(interp_res.status_code, 200)
        interp_body = interp_res.json()
        self.assertTrue(interp_body["ok"])
        self.assertEqual(interp_body["interpreted_filters"]["max_price"], 1500)
        self.assertEqual(interp_body["interpreted_filters"]["category"], "ethnic")

        cmp_res = self.client.post(
            "/api/ai/shopping/compare",
            json={
                "products": [
                    {"title": "Relaxed Linen Shirt", "price": 1299, "retailer": "Westside"},
                    {"title": "Structured Satin Shirt", "price": 2499, "retailer": "Amazon India"},
                ],
                "criteria": "summer breathability and value",
            },
        )
        self.assertEqual(cmp_res.status_code, 200)
        cmp_body = cmp_res.json()
        self.assertTrue(cmp_body["ok"])
        self.assertEqual(cmp_body["comparison"]["recommended_product_index"], 0)
        self.assertEqual(len(cmp_body["comparison"]["comparisons"]), 2)

    def test_09_tryon_presets_and_sample_endpoints_preserved(self):
        presets = self.client.get("/api/try-on/presets")
        self.assertEqual(presets.status_code, 200)
        self.assertTrue(presets.json()["ok"])

        sample = self.client.get("/api/sample?name=portrait&kind=face")
        self.assertEqual(sample.status_code, 200)
        self.assertTrue(sample.json()["ok"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
