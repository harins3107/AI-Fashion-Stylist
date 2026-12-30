"""
Match My Outfit — End-to-End Orchestrator Service.

Coordinates Phases 1–8 cleanly while keeping all existing backend pipelines intact:
1. Session caching of GarmentAnalysisResult so users can customise preferences
   or request alternatives without re-uploading or re-analyzing the garment.
2. Personal profile integration without requesting redundant photographs.
3. Styling intent interpretation via central AIModelManager (Gemini -> Ollama).
4. Real product retrieval via existing Shopping Studio multi-provider router.
5. Hard constraints + 7-dimension adaptive compatibility ranking.
6. Evidence-based outfit presentation via RecommendationPresentationAgent
   (with deterministic fallback if AI presentation is unavailable).
7. Structured feedback persistence.
"""

from __future__ import annotations

import asyncio
import threading
import time
import uuid
from typing import Any, Dict, List, Optional, Set

from backend.ai.base import AIRequest
from backend.ai.model_manager import AIModelManager, get_ai_manager
from backend.ai.ollama_service import _clean_and_parse_garment_json
from backend.matching.compatibility_engine import (
    extract_canonical_product_keys,
    garment_to_outfit_piece,
    product_to_outfit_piece,
    rank_matching_candidates,
)
from backend.matching.feedback_store import MatchFeedbackStore, get_feedback_store
from backend.matching.garment_analyzer import (
    analyze_garment_for_matching,
    evaluate_visual_model_capabilities,
)
from backend.matching.intent_interpreter import interpret_styling_intent
from backend.matching.knowledge_base import retrieve_relevant_knowledge
from backend.matching.models import (
    GarmentAnalysisResult,
    MatchRecommendationResponse,
    MatchedProductItem,
    StylingSpecification,
    UncertainField,
)
from backend.matching.profile_context import (
    ExtendedPersonalProfile,
    resolve_personal_profile,
)
from backend.matching.prompts import (
    RECOMMENDATION_PRESENTATION_SCHEMA,
    build_recommendation_presentation_prompt,
)
from backend.matching.retriever import retrieve_candidates_for_categories
from backend.shopping.providers.base import BaseProductSearchProvider


class _SessionGarmentCache:
    """Lightweight in-memory TTL cache storing analyzed garments for instant customisation."""

    def __init__(self, max_entries: int = 128, ttl_seconds: int = 3600) -> None:
        self._lock = threading.Lock()
        self._entries: Dict[str, tuple[float, GarmentAnalysisResult]] = {}
        self._max_entries = max_entries
        self._ttl = ttl_seconds

    def put(self, session_id: str, analysis: GarmentAnalysisResult) -> None:
        with self._lock:
            now = time.monotonic()
            # Evict expired entries
            expired = [k for k, (ts, _) in self._entries.items() if now - ts > self._ttl]
            for k in expired:
                del self._entries[k]
            if len(self._entries) >= self._max_entries:
                oldest = min(self._entries.items(), key=lambda kv: kv[1][0])[0]
                del self._entries[oldest]
            self._entries[session_id] = (now, analysis)

    def get(self, session_id: str) -> Optional[GarmentAnalysisResult]:
        with self._lock:
            item = self._entries.get(session_id)
            if not item:
                return None
            ts, analysis = item
            if time.monotonic() - ts > self._ttl:
                del self._entries[session_id]
                return None
            return analysis


_SESSION_CACHE = _SessionGarmentCache()


class _SessionFeatureSnapshotCache:
    """TTL cache mapping (session_id, product_id) -> 7-dim feature_snapshot for feedback enrichment."""

    def __init__(self, max_entries: int = 2048, ttl_seconds: int = 3600) -> None:
        self._lock = threading.Lock()
        self._entries: Dict[tuple[str, str], tuple[float, Dict[str, Any]]] = {}
        self._max_entries = max_entries
        self._ttl = ttl_seconds

    def put_batch(self, session_id: str, snapshots: Dict[str, Dict[str, Any]]) -> None:
        if not session_id or not snapshots:
            return
        with self._lock:
            now = time.monotonic()
            expired = [k for k, (ts, _) in self._entries.items() if now - ts > self._ttl]
            for k in expired:
                del self._entries[k]
            for pid, snap in snapshots.items():
                if len(self._entries) >= self._max_entries:
                    oldest = min(self._entries.items(), key=lambda kv: kv[1][0])[0]
                    del self._entries[oldest]
                self._entries[(session_id, pid)] = (now, dict(snap))

    def get(self, session_id: str, product_id: str) -> Optional[Dict[str, Any]]:
        if not session_id or not product_id:
            return None
        with self._lock:
            item = self._entries.get((session_id, product_id))
            if not item:
                return None
            ts, snap = item
            if time.monotonic() - ts > self._ttl:
                del self._entries[(session_id, product_id)]
                return None
            return dict(snap)


_SESSION_SNAPSHOT_CACHE = _SessionFeatureSnapshotCache()
_SESSION_OUTFIT_SNAPSHOT_CACHE = _SessionFeatureSnapshotCache(max_entries=512, ttl_seconds=3600)


class _SessionRawImageCache:
    """Small TTL cache storing uploaded garment bytes for optional Model 2 matching."""

    def __init__(self, max_entries: int = 32, ttl_seconds: int = 1800) -> None:
        self._lock = threading.Lock()
        self._entries: Dict[str, tuple[float, bytes]] = {}
        self._max_entries = max_entries
        self._ttl = ttl_seconds

    def put(self, session_id: str, data: bytes) -> None:
        if not session_id or not data:
            return
        with self._lock:
            now = time.monotonic()
            expired = [k for k, (ts, _) in self._entries.items() if now - ts > self._ttl]
            for k in expired:
                del self._entries[k]
            if len(self._entries) >= self._max_entries:
                oldest = min(self._entries.items(), key=lambda kv: kv[1][0])[0]
                del self._entries[oldest]
            self._entries[session_id] = (now, data)

    def get(self, session_id: str) -> Optional[bytes]:
        if not session_id:
            return None
        with self._lock:
            item = self._entries.get(session_id)
            if not item:
                return None
            ts, data = item
            if time.monotonic() - ts > self._ttl:
                del self._entries[session_id]
                return None
            return data


_SESSION_IMAGE_CACHE = _SessionRawImageCache()


def _compute_optional_model2_visual_scores(
    *,
    base_image_bytes: Optional[bytes],
    candidates_by_category: Dict[str, List[Any]],
    garment: GarmentAnalysisResult,
    max_candidates_per_cat: int = 12,
) -> Tuple[Dict[str, float], Dict[str, Any]]:
    """
    Optional Model 2 (`Marqo/marqo-fashionSigLIP` INT8 ONNX + EmbeddingCache) visual scoring.
    Strictly disabled when `ML_MODEL2_VISUAL_MATCHER_ENABLED=false` (default).
    Falls back cleanly to `{}` on any network/decode/model/RAM error.
    """
    from backend.ml.inference.ml_feature_flags import get_ml_feature_flags

    flags = get_ml_feature_flags()
    if not flags.model2_visual_matcher_enabled:
        return {}, {"model2_used": False, "model2_fallback_reason": "disabled_by_feature_flag"}
    if not base_image_bytes:
        return {}, {"model2_used": False, "model2_fallback_reason": "no_base_image_bytes"}

    try:
        import io
        import httpx
        from PIL import Image
        from backend.ml.inference.embedding_cache import hash_bytes, hash_text
        from backend.ml.inference.visual_matcher import get_optional_visual_matcher

        matcher = get_optional_visual_matcher()
        base_img = Image.open(io.BytesIO(base_image_bytes)).convert("RGB")
        base_vec, base_meta = matcher.embed_image(base_img, image_bytes=base_image_bytes)
        if base_vec is None:
            return {}, {
                "model2_used": False,
                "model2_fallback_reason": base_meta.get("fallback_reason", "base_embed_unavailable"),
            }

        scores: Dict[str, float] = {}
        cache_hits = 1 if base_meta.get("cache_hit") else 0
        encoded_count = 0
        proj_applied = False

        with httpx.Client(timeout=4.0, follow_redirects=True) as client:
            for target_cat, cands in candidates_by_category.items():
                for prod in cands[:max_candidates_per_cat]:
                    img_url = getattr(prod, "image_url", None)
                    if not img_url or not str(img_url).startswith(("http://", "https://")):
                        continue
                    url_key = hash_text(str(img_url))
                    # Check cache first without downloading the thumbnail!
                    cached_vec = matcher._cache.get("marqo_fashionsiglip_int8_v1", f"img:{url_key}")
                    if cached_vec is not None:
                        cand_vec = cached_vec
                        cache_hits += 1
                    else:
                        try:
                            r = client.get(str(img_url))
                            if r.status_code != 200 or not r.content:
                                continue
                            c_img = Image.open(io.BytesIO(r.content)).convert("RGB")
                            cand_vec, c_meta = matcher.embed_image(c_img, content_key=url_key)
                            if cand_vec is None:
                                continue
                            if c_meta.get("cache_hit"):
                                cache_hits += 1
                            else:
                                encoded_count += 1
                        except Exception:
                            continue

                    pair_res = matcher.score_visual_pair(
                        base_vec,
                        cand_vec,
                        cat_a=garment.main_category,
                        cat_b=target_cat,
                        cultural_context=garment.cultural_context,
                    )
                    scores[prod.id] = float(pair_res["visual_score_100"])
                    proj_applied = proj_applied or bool(pair_res.get("projection_head_applied"))

        return scores, {
            "model2_used": True,
            "model2_scored_candidates": len(scores),
            "model2_cache_hits": cache_hits,
            "model2_fresh_encodings": encoded_count,
            "model2_projection_head_applied": proj_applied,
        }
    except Exception as exc:
        return {}, {
            "model2_used": False,
            "model2_fallback_reason": f"model2_exception:{type(exc).__name__}",
        }


def _evaluate_complete_outfits_v2(
    *,
    garment: GarmentAnalysisResult,
    spec: StylingSpecification,
    profile: ExtendedPersonalProfile,
    recs_by_category: Dict[str, List[MatchedProductItem]],
    visual_similarity_map: Optional[Dict[str, float]] = None,
    max_outfits: int = 3,
) -> List[Dict[str, Any]]:
    """
    Assemble and evaluate up to `max_outfits` diverse complete multi-category outfits
    using Outfit Intelligence v2 graph scoring G=(V, E), selecting cohesive full looks
    rather than isolated per-category #1 picks.
    """
    import itertools
    from backend.ml.compatibility.outfit_intelligence import evaluate_complete_outfit
    from backend.shopping.models import ProductCandidate

    non_empty_cats = [c for c, items in recs_by_category.items() if items]
    if not non_empty_cats:
        return []

    base_piece = garment_to_outfit_piece(garment)

    # Cap combinations cleanly (up to top-3 for <=2 cats, top-2 for 3-4 cats; max 24 graphs)
    pool_width = 3 if len(non_empty_cats) <= 2 else 2
    per_cat_pools = [recs_by_category[c][:pool_width] for c in non_empty_cats[:4]]
    combos = list(itertools.product(*per_cat_pools))[:24]

    piece_cache: Dict[str, Any] = {}
    scored_combos: List[Tuple[Any, Tuple[MatchedProductItem, ...]]] = []

    for idx, combo in enumerate(combos):
        pieces = [base_piece]
        for item in combo:
            prod_dict = item.product
            pid = str(prod_dict.get("id") or "")
            cache_key = f"{item.target_category}:{pid}"
            cached_piece = piece_cache.get(cache_key)
            if cached_piece is None:
                pc = ProductCandidate(
                    id=pid,
                    title=str(prod_dict.get("title") or ""),
                    retailer=str(prod_dict.get("retailer") or ""),
                    retailer_id=str(prod_dict.get("retailer_id") or ""),
                    category=str(prod_dict.get("category") or item.target_category),
                    product_url=str(prod_dict.get("product_url") or ""),
                    image_url=str(prod_dict.get("image_url") or ""),
                    price=prod_dict.get("price"),
                    color=prod_dict.get("color"),
                    color_hex=prod_dict.get("color_hex"),
                    rating=prod_dict.get("rating"),
                    in_stock=prod_dict.get("in_stock", True),
                    description=str(prod_dict.get("description") or ""),
                    brand=prod_dict.get("brand"),
                )
                vis_s = visual_similarity_map.get(pc.id) if visual_similarity_map else None
                cached_piece = product_to_outfit_piece(
                    pc, target_category=item.target_category, visual_similarity_score=vis_s
                )
                piece_cache[cache_key] = cached_piece
            pieces.append(cached_piece)

        ev = evaluate_complete_outfit(
            outfit_id=f"outfit_opt_{idx + 1}",
            pieces=pieces,
            occasion=spec.occasion,
            desired_style=spec.style or garment.style,
            harmony_preference=spec.color_harmony_preference,
            budget_max_inr=spec.budget_max_inr if spec.budget_scope == "total_outfit" else None,
            comfort_constraints=spec.comfort_constraints,
            excluded_colors=spec.excluded_colors,
            preferred_colors=spec.color_preferences,
            profile=profile,
        )
        scored_combos.append((ev, combo))

    if not scored_combos:
        return []

    scored_combos.sort(key=lambda pair: pair[0].overall_score, reverse=True)

    # Pick diverse complete outfits (each subsequent look differs by at least 1 product)
    chosen: List[Tuple[Any, Tuple[MatchedProductItem, ...]]] = []
    chosen_id_sets: List[Set[str]] = []
    for ev, combo in scored_combos:
        id_set = {str(it.product.get("id") or "") for it in combo}
        if not chosen or all(id_set != prev for prev in chosen_id_sets):
            chosen.append((ev, combo))
            chosen_id_sets.append(id_set)
        if len(chosen) >= max(1, max_outfits):
            break

    labels = ("Top Recommended Look", "Alternative Styling Option", "Distinct Pairing Option")
    outfits_out: List[Dict[str, Any]] = []
    for rank_i, (ev, combo) in enumerate(chosen):
        edges = ev.pairwise_edges
        avg_color = round(sum(e.color_score for e in edges) / len(edges), 1) if edges else 75.0
        avg_sil = round(sum(e.silhouette_score for e in edges) / len(edges), 1) if edges else 75.0
        avg_fab = round(sum(e.fabric_score for e in edges) / len(edges), 1) if edges else 75.0
        gi = ev.graph_interactions or {}
        priced = [float(it.product["price"]) for it in combo if it.product.get("price") is not None]
        total_price = round(sum(priced), 2) if priced else None

        outfits_out.append(
            {
                "outfit_id": f"complete_outfit_{rank_i + 1}",
                "label": labels[rank_i] if rank_i < len(labels) else f"Option {rank_i + 1}",
                "engine_version": "outfit_intelligence_v2",
                "overall_score": round(ev.overall_score, 1),
                "outfit_compatibility_score": round(ev.outfit_compatibility_score, 1),
                "occasion_context_score": round(ev.occasion_context_score, 1),
                "personal_preference_score": round(ev.personal_preference_score, 1),
                "color_harmony_score": avg_color,
                "silhouette_coordination_score": avg_sil,
                "fabric_coordination_score": avg_fab,
                "pattern_coordination_score": round(float(gi.get("pattern_coordination_score", 84.0)), 1),
                "footwear_accessory_score": round(float(gi.get("footwear_accessory_score", ev.outfit_compatibility_score)), 1),
                "confidence_score": round(ev.confidence_score, 2),
                "accessory_impact": ev.accessory_impact,
                "hard_constraints_passed": ev.hard_constraints_passed,
                "conflicts": list(ev.conflicts),
                "strengths": list(ev.strengths[:4]),
                "explanation": ev.explanation,
                "styling_tip": ev.styling_tip,
                "total_estimated_price_inr": total_price,
                "recommended_combination": [
                    {
                        "target_category": it.target_category,
                        "product_id": it.product.get("id"),
                        "title": it.product.get("title"),
                        "formatted_price": it.product.get("formatted_price"),
                        "price": it.product.get("price"),
                        "retailer": it.product.get("retailer"),
                        "retailer_id": it.product.get("retailer_id"),
                        "product_url": it.product.get("product_url"),
                        "image_url": it.product.get("image_url"),
                    }
                    for it in combo
                ],
            }
        )

    return outfits_out


def _evaluate_best_complete_outfit_v2(
    *,
    garment: GarmentAnalysisResult,
    spec: StylingSpecification,
    profile: ExtendedPersonalProfile,
    recs_by_category: Dict[str, List[MatchedProductItem]],
    visual_similarity_map: Optional[Dict[str, float]] = None,
) -> Optional[Dict[str, Any]]:
    """
    Assemble and evaluate complete multi-category outfits using Outfit Intelligence v2
    graph scoring G=(V, E), returning the highest-coherence full combination.
    """
    outfits = _evaluate_complete_outfits_v2(
        garment=garment,
        spec=spec,
        profile=profile,
        recs_by_category=recs_by_category,
        visual_similarity_map=visual_similarity_map,
        max_outfits=1,
    )
    return outfits[0] if outfits else None


def get_cached_feature_snapshot(session_id: str, product_id: str) -> Optional[Dict[str, Any]]:
    """Retrieve the 7-dimension ranking feature snapshot for a recently served recommendation."""
    return _SESSION_SNAPSHOT_CACHE.get(session_id, product_id)


def get_cached_outfit_snapshot(session_id: str, outfit_id: str) -> Optional[Dict[str, Any]]:
    """Retrieve the complete outfit evaluation snapshot for a recently served recommended outfit."""
    return _SESSION_OUTFIT_SNAPSHOT_CACHE.get(session_id, outfit_id)


def _garment_from_dict(data: Dict[str, Any]) -> GarmentAnalysisResult:
    """Rehydrate a GarmentAnalysisResult sent back by the frontend during customisation."""
    raw_fab = data.get("fabric_appearance")
    if isinstance(raw_fab, dict):
        fab = UncertainField(
            value=raw_fab.get("value"),
            confidence=float(raw_fab.get("confidence", 0.0)),
            uncertain=bool(raw_fab.get("uncertain", True)),
            note=raw_fab.get("note"),
        )
    else:
        fab = UncertainField(value=None, confidence=0.0, uncertain=True)

    return GarmentAnalysisResult(
        garment_id=str(data.get("garment_id") or "garment-cached"),
        source_type=str(data.get("source_type") or "upload"),
        title=str(data.get("title") or "Garment"),
        main_category=str(data.get("main_category") or "tops"),
        subcategory=data.get("subcategory"),
        primary_color=str(data.get("primary_color") or "Neutral"),
        primary_color_hex=data.get("primary_color_hex"),
        secondary_colors=list(data.get("secondary_colors") or []),
        pattern=str(data.get("pattern") or "Solid"),
        fabric_appearance=fab,
        silhouette=data.get("silhouette"),
        neckline=data.get("neckline"),
        sleeve_type=data.get("sleeve_type"),
        length=data.get("length"),
        embellishments=list(data.get("embellishments") or []),
        formality=str(data.get("formality") or "smart_casual"),
        style=str(data.get("style") or "Classic"),
        cultural_context=str(data.get("cultural_context") or "universal"),
        suitable_occasions=list(data.get("suitable_occasions") or []),
        overall_confidence=float(data.get("overall_confidence", 0.75)),
        uncertain_attributes=list(data.get("uncertain_attributes") or []),
        visual_representation=dict(data.get("visual_representation") or {}),
        provider=str(data.get("provider") or "cached"),
        model=str(data.get("model") or ""),
        fallback_used=bool(data.get("fallback_used", False)),
        notes=list(data.get("notes") or []),
    )


def _deterministic_presentation(
    garment: GarmentAnalysisResult,
    spec: StylingSpecification,
    profile_summary: Dict[str, Any],
    all_items: List[MatchedProductItem],
) -> Dict[str, Any]:
    occ_text = f" for {spec.occasion}" if spec.occasion else ""
    style_text = spec.style or garment.style or "refined"
    budget_text = (
        f" within your ₹{int(spec.budget_max_inr):,} budget"
        if spec.budget_max_inr is not None
        else ""
    )

    if not all_items:
        return {
            "headline": f"No verified matches found{budget_text}",
            "styling_overview": (
                f"We could not find live in-stock listings matching all constraints for your "
                f"{garment.primary_color} {garment.subcategory or garment.title}{occ_text}. "
                "Try slightly raising the budget cap, clearing an excluded colour, or enabling all 5 retailers."
            ),
            "color_story": f"Anchor around {garment.primary_color} using {spec.color_harmony_preference.replace('_', ' ')} harmony.",
            "profile_note": profile_summary["suggestions"][0] if profile_summary.get("suggestions") else None,
        }

    return {
        "headline": f"{style_text} pairings for your {garment.primary_color} {garment.subcategory or garment.title}{occ_text}",
        "styling_overview": (
            f"Curated {len(all_items)} real retailer match(es) across "
            f"{', '.join(spec.required_categories)}{budget_text}, ranked by colour harmony, "
            "occasion suitability, and your preferences."
        ),
        "color_story": (
            f"Built around {garment.primary_color} with {spec.color_harmony_preference.replace('_', ' ')} "
            "colour balance to keep visual focus cohesive."
        ),
        "profile_note": profile_summary["suggestions"][0] if profile_summary.get("suggestions") else None,
    }


def _enrich_presentation_with_ai(
    *,
    garment: GarmentAnalysisResult,
    spec: StylingSpecification,
    profile_summary: Dict[str, Any],
    all_items: List[MatchedProductItem],
    knowledge_snippet: str,
    manager: AIModelManager,
) -> tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Use RecommendationPresentationAgent (Gemini -> Ollama) to craft polished, concise,
    evidence-based explanations strictly grounded in real retrieved product IDs.
    """
    fallback_pres = _deterministic_presentation(garment, spec, profile_summary, all_items)
    if not all_items:
        return fallback_pres, {"presentation_provider": "deterministic"}

    top_for_prompt = [
        {
            "product_id": item.product["id"],
            "title": item.product["title"],
            "retailer": item.product["retailer"],
            "price": item.product.get("formatted_price"),
            "color": item.product.get("color"),
            "target_category": item.target_category,
            "compatibility_score": item.compatibility_score,
            "initial_evidence": item.why_it_matches,
        }
        for item in all_items[:8]
    ]

    sys_prompt, usr_prompt = build_recommendation_presentation_prompt(
        garment_summary={
            "title": garment.title,
            "category": garment.main_category,
            "subcategory": garment.subcategory,
            "primary_color": garment.primary_color,
            "pattern": garment.pattern,
            "embellishments": garment.embellishments,
            "style": garment.style,
        },
        spec_summary={
            "required_categories": spec.required_categories,
            "occasion": spec.occasion,
            "style": spec.style,
            "color_harmony_preference": spec.color_harmony_preference,
            "budget_max_inr": spec.budget_max_inr,
            "comfort_constraints": spec.comfort_constraints,
        },
        profile_summary={
            "profile_available": profile_summary.get("profile_available"),
            "palette_name": profile_summary.get("palette_name"),
            "undertone_code": profile_summary.get("undertone_code"),
            "face_shape": profile_summary.get("face_shape"),
            "body_proportion": profile_summary.get("body_proportion"),
        },
        top_candidates=top_for_prompt,
        knowledge_snippet=knowledge_snippet,
    )

    resp = manager.generate(
        AIRequest(
            feature="match_recommendation_presentation",
            prompt=usr_prompt,
            system_instruction=sys_prompt,
            response_mime_type="application/json",
            response_schema=RECOMMENDATION_PRESENTATION_SCHEMA,
            temperature=0.4,
            max_output_tokens=700,
        )
    )
    if not resp.ok:
        return fallback_pres, {
            "presentation_provider": "deterministic_fallback",
            "presentation_error_code": resp.error_code,
        }

    parsed = resp.parsed_json if isinstance(resp.parsed_json, dict) else None
    if not parsed:
        cand, _ = _clean_and_parse_garment_json(resp.content)
        if isinstance(cand, dict):
            parsed = cand

    if not parsed:
        return fallback_pres, {"presentation_provider": "deterministic_fallback"}

    # Validate & apply ONLY grounded product_id explanations
    valid_ids = {item.product["id"] for item in all_items}
    exp_map: Dict[str, Dict[str, str]] = {}
    for entry in parsed.get("item_explanations") or []:
        if isinstance(entry, dict) and entry.get("product_id") in valid_ids:
            exp_map[entry["product_id"]] = {
                "why_it_matches": str(entry.get("why_it_matches") or "").strip(),
                "styling_tip": str(entry.get("styling_tip") or "").strip(),
            }

    for item in all_items:
        pid = item.product["id"]
        if pid in exp_map:
            if exp_map[pid]["why_it_matches"]:
                item.why_it_matches = exp_map[pid]["why_it_matches"]
            if exp_map[pid]["styling_tip"]:
                item.styling_tip = exp_map[pid]["styling_tip"]

    presentation = {
        "headline": str(parsed.get("headline") or fallback_pres["headline"]).strip(),
        "styling_overview": str(parsed.get("styling_overview") or fallback_pres["styling_overview"]).strip(),
        "color_story": str(parsed.get("color_story") or fallback_pres["color_story"]).strip(),
        "profile_note": (
            str(parsed.get("profile_note")).strip()
            if parsed.get("profile_note") not in (None, "", "null")
            else fallback_pres["profile_note"]
        ),
    }
    return presentation, {
        "presentation_provider": resp.provider,
        "presentation_model": resp.model,
        "presentation_fallback_used": resp.fallback_used,
        "presentation_latency_ms": resp.latency_ms,
    }


async def run_match_my_outfit(
    *,
    session_id: Optional[str] = None,
    image_data_url: Optional[str] = None,
    additional_images: Optional[List[str]] = None,
    wardrobe_item_id: Optional[str] = None,
    wardrobe_item: Optional[Dict[str, Any]] = None,
    garment_analysis_override: Optional[Dict[str, Any]] = None,
    styling_request: str = "",
    customizations: Optional[Dict[str, Any]] = None,
    raw_user_context: Optional[Dict[str, Any]] = None,
    auth_header: Optional[str] = None,
    exclude_product_ids: Optional[List[str]] = None,
    alternatives_offset: int = 0,
    per_category_limit: int = 6,
    use_ai_presentation: bool = True,
    manager: Optional[AIModelManager] = None,
    provider_override: Optional[BaseProductSearchProvider] = None,
    feedback_store: Optional[MatchFeedbackStore] = None,
) -> MatchRecommendationResponse:
    """
    Execute the complete Match My Outfit pipeline (or instant customisation/alternatives
    re-run reusing cached garment analysis).
    """
    active_session_id = (session_id or "").strip() or f"match-{uuid.uuid4().hex[:10]}"
    mgr = manager or get_ai_manager()
    fb_store = feedback_store or get_feedback_store()

    # 1. Resolve or analyze base garment (reuse cached analysis during customization!)
    garment: Optional[GarmentAnalysisResult] = None
    if garment_analysis_override and isinstance(garment_analysis_override, dict):
        garment = _garment_from_dict(garment_analysis_override)
        _SESSION_CACHE.put(active_session_id, garment)
    elif not image_data_url and not wardrobe_item and not wardrobe_item_id:
        garment = _SESSION_CACHE.get(active_session_id)

    if garment is None:
        ok, analyzed, err_msg, err_code = await asyncio.to_thread(
            analyze_garment_for_matching,
            image_data_url=image_data_url,
            additional_images=additional_images,
            wardrobe_item_id=wardrobe_item_id,
            wardrobe_item=wardrobe_item,
            manager=mgr,
        )
        if not ok or analyzed is None:
            return MatchRecommendationResponse(
                ok=False,
                session_id=active_session_id,
                error=err_msg or "Could not analyze garment.",
                error_code=err_code or "GARMENT_ANALYSIS_FAILED",
            )
        garment = analyzed
        _SESSION_CACHE.put(active_session_id, garment)

    # Cache uploaded image bytes for optional Model 2 visual matching across turns
    if image_data_url:
        try:
            from backend.core.image_utils import decode_data_url_bytes

            raw_img_bytes, _ = decode_data_url_bytes(image_data_url)
            if raw_img_bytes:
                _SESSION_IMAGE_CACHE.put(active_session_id, raw_img_bytes)
        except Exception:
            pass

    # 2. Resolve personal profile (non-dogmatic, reuses existing profile system)
    profile: ExtendedPersonalProfile = await asyncio.to_thread(
        resolve_personal_profile,
        raw_user_context=raw_user_context,
        auth_header=auth_header,
    )
    profile_summary = profile.to_guidance_summary()

    # Merge profile preferred retailers if user didn't explicitly pick retailers
    merged_custom = dict(customizations or {})
    if not merged_custom.get("preferred_retailers") and profile.preferred_retailers:
        merged_custom["preferred_retailers"] = list(profile.preferred_retailers)

    # 3. Interpret natural-language styling intent + customisation overrides
    spec: StylingSpecification = await asyncio.to_thread(
        interpret_styling_intent,
        user_request=styling_request,
        garment=garment,
        customizations=merged_custom or None,
        use_ai=True,
        manager=mgr,
    )

    topics, kb_snippet = retrieve_relevant_knowledge(
        garment_category=garment.main_category,
        cultural_context=garment.cultural_context,
        target_categories=spec.required_categories,
        occasion=spec.occasion,
        has_profile=profile.has_any_profile,
        max_chunks=5,
    )

    if spec.needs_clarification:
        return MatchRecommendationResponse(
            ok=True,
            session_id=active_session_id,
            garment_analysis=garment,
            styling_spec=spec,
            profile_summary=profile_summary,
            knowledge_topics_applied=topics,
            outfit_presentation={
                "headline": "Quick clarification needed",
                "styling_overview": spec.clarification_question or "Please tell us what categories or occasion you are styling for.",
                "color_story": "",
                "profile_note": None,
            },
            ai_metadata={
                "garment_provider": garment.provider,
                "intent_provider": spec.provider,
            },
        )

    # 4. Retrieve real product candidates using existing Shopping Studio router
    retrieval = await retrieve_candidates_for_categories(
        garment=garment,
        spec=spec,
        alternatives_offset=alternatives_offset,
        per_category_fetch_limit=max(16, per_category_limit * 3),
        provider_override=provider_override,
    )

    # Combine explicit exclusions + persistent session negative feedback exclusions.
    # SECURITY: Derive `session_user_id` strictly from server-side token validation
    # (NEVER trust client-supplied `raw_user_context["user_id"]`).
    if auth_header:
        from backend.core.auth import validate_supabase_token

        verified_auth_user = await asyncio.to_thread(validate_supabase_token, auth_header)
        session_user_id = str(verified_auth_user["id"]) if (verified_auth_user and verified_auth_user.get("id")) else "guest"
    else:
        session_user_id = "guest"
    session_neg_ids = fb_store.get_session_exclusions(active_session_id, user_id=session_user_id)
    session_neg_keys = fb_store.get_session_exclusion_keys(active_session_id, user_id=session_user_id)

    excluded_ids: Set[str] = {str(pid).strip() for pid in (exclude_product_ids or []) if str(pid).strip()} | session_neg_ids
    excluded_keys: Set[str] = set(session_neg_keys)
    for pid in excluded_ids:
        excluded_keys.add(f"id:{pid.lower()}")
        if pid.lower().startswith("amz_in_") and len(pid) >= 17:
            excluded_keys.add(f"asin:{pid[7:].upper()}")
        cached_snap = _SESSION_SNAPSHOT_CACHE.get(active_session_id, pid)
        if isinstance(cached_snap, dict):
            for ck in cached_snap.get("canonical_keys") or []:
                if ck:
                    excluded_keys.add(str(ck).lower())
            if cached_snap.get("asin"):
                excluded_keys.add(f"asin:{str(cached_snap['asin']).upper()}")
            if cached_snap.get("normalized_url"):
                excluded_keys.add(f"url:{str(cached_snap['normalized_url']).lower()}")

    # Optional Model 2 Visual Matching (OFF by default; bounded <=25% visual influence; never overrides rules)
    base_img_bytes = _SESSION_IMAGE_CACHE.get(active_session_id)
    visual_sim_map, model2_meta = await asyncio.to_thread(
        _compute_optional_model2_visual_scores,
        base_image_bytes=base_img_bytes,
        candidates_by_category=retrieval["candidates_by_category"],
        garment=garment,
    )

    from backend.ml.inference.ml_feature_flags import get_ml_feature_flags

    ml_flags = get_ml_feature_flags()
    use_v2 = ml_flags.outfit_intelligence_v2_enabled

    # 5. Apply deterministic hard constraints + adaptive compatibility ranking (v2 or baseline_7dim_v1)
    # NOTE: Model 3 remains strictly disabled and out of the production ranking path.
    recs_by_category: Dict[str, List[MatchedProductItem]] = {}
    all_recs: List[MatchedProductItem] = []
    has_more_alternatives = False
    rejection_summary: Dict[str, Dict[str, int]] = {}
    candidates_excluded_count = 0

    for target_cat in spec.required_categories:
        raw_cands = retrieval["candidates_by_category"].get(target_cat, [])
        ranked_all, rejected = rank_matching_candidates(
            candidates=raw_cands,
            target_category=target_cat,
            garment=garment,
            spec=spec,
            profile=profile,
            per_item_budget_max=retrieval["per_item_budget_max"],
            excluded_product_ids=excluded_ids,
            excluded_canonical_keys=excluded_keys,
            visual_similarity_map=visual_sim_map or None,
            use_outfit_intelligence_v2=use_v2,
            limit=max(per_category_limit + 4, 12),
        )
        rejection_summary[target_cat] = rejected
        candidates_excluded_count += int(rejected.get("excluded_by_user_or_pagination", 0))
        visible = ranked_all[:per_category_limit]
        if len(ranked_all) > per_category_limit:
            has_more_alternatives = True
        recs_by_category[target_cat] = visible
        all_recs.extend(visible)

    # Sort combined list by compatibility score descending
    all_recs.sort(key=lambda it: it.compatibility_score, reverse=True)

    # 5b. Whole-Outfit Graph Evaluation (when Outfit Intelligence v2 is enabled)
    whole_outfit_eval: Optional[Dict[str, Any]] = None
    recommended_outfits: List[Dict[str, Any]] = []
    if use_v2 and all_recs:
        try:
            recommended_outfits = _evaluate_complete_outfits_v2(
                garment=garment,
                spec=spec,
                profile=profile,
                recs_by_category=recs_by_category,
                visual_similarity_map=visual_sim_map or None,
                max_outfits=3,
            )
            whole_outfit_eval = recommended_outfits[0] if recommended_outfits else None
            if recommended_outfits:
                _SESSION_OUTFIT_SNAPSHOT_CACHE.put_batch(
                    active_session_id,
                    {o["outfit_id"]: o for o in recommended_outfits if o.get("outfit_id")},
                )
        except Exception:
            whole_outfit_eval = None
            recommended_outfits = []

    # Cache 7-dim feature snapshots + canonical product identity keys per served product
    from backend.shopping.models import ProductCandidate
    from backend.shopping.url_utils import extract_asin, normalize_product_url

    per_item_budget = retrieval.get("per_item_budget_max")
    snapshot_batch: Dict[str, Dict[str, Any]] = {}
    for rank_idx, item in enumerate(all_recs, start=1):
        prod = item.product
        pid = str(prod.get("id") or "")
        if not pid:
            continue
        price_val = prod.get("price")
        price_ratio = (
            round(float(price_val) / float(per_item_budget), 4)
            if (price_val is not None and per_item_budget is not None and float(per_item_budget) > 0)
            else None
        )
        raw_attrs = prod.get("raw_attributes") if isinstance(prod.get("raw_attributes"), dict) else {}
        pc_for_keys = ProductCandidate(
            id=pid,
            title=str(prod.get("title") or ""),
            retailer=str(prod.get("retailer") or ""),
            retailer_id=str(prod.get("retailer_id") or ""),
            category=prod.get("category"),
            product_url=str(prod.get("product_url") or ""),
            image_url=prod.get("image_url"),
            asin=prod.get("asin"),
            raw_attributes=raw_attrs,
        )
        canon_keys = sorted(extract_canonical_product_keys(pc_for_keys))
        asin_val = prod.get("asin") or extract_asin(prod.get("product_url"))
        norm_url = normalize_product_url(prod.get("product_url"))
        if norm_url and "google." in norm_url:
            norm_url = None
        merged_ids = list(raw_attrs.get("merged_product_ids") or [])
        style_low = str(spec.style or garment.style or "").lower()
        cultural_domain = (
            "fusion"
            if ("fusion" in style_low or "indo-western" in style_low)
            else str(garment.cultural_context or "universal").lower()
        )
        bd = item.breakdown
        snapshot_batch[pid] = {
            "schema_version": "1.1",
            "is_synthetic": False,
            "asin": asin_val,
            "normalized_url": norm_url,
            "merged_product_ids": merged_ids,
            "canonical_keys": canon_keys,
            "cultural_domain": cultural_domain,
            "required_categories": list(spec.required_categories),
            "styling_intent": {
                "occasion": spec.occasion,
                "style": spec.style or garment.style,
                "harmony_preference": spec.color_harmony_preference,
                "budget_max_inr": spec.budget_max_inr,
                "budget_scope": spec.budget_scope,
                "comfort_constraints": list(spec.comfort_constraints),
            },
            "engine_config": {
                "active_engine": "outfit_intelligence_v2" if use_v2 else "baseline_7dim_v1",
                "outfit_intelligence_v2_enabled": bool(ml_flags.outfit_intelligence_v2_enabled),
                "model1_detector_enabled": bool(ml_flags.model1_detector_enabled),
                "model2_visual_matcher_enabled": bool(ml_flags.model2_visual_matcher_enabled),
                "model2_projection_head_enabled": bool(ml_flags.model2_projection_head_enabled),
                "model3_ranker_enabled": bool(ml_flags.model3_ranker_enabled),
            },
            "color_harmony": round(bd.color_harmony, 2),
            "style_compatibility": round(bd.style_compatibility, 2),
            "occasion_compatibility": round(bd.occasion_compatibility, 2),
            "visual_compatibility": round(bd.visual_compatibility, 2),
            "personal_profile_fit": round(bd.personal_profile_fit, 2),
            "user_preferences": round(bd.user_preferences, 2),
            "budget_availability": round(bd.budget_availability, 2),
            "weights_used": {k: round(v, 4) for k, v in bd.weights_used.items()},
            "harmony_rule": bd.harmony_rule,
            "hard_constraints_passed": bd.hard_constraints_passed,
            "rank_position": rank_idx,
            "price": price_val,
            "budget_max_inr": per_item_budget,
            "price_to_budget_ratio": price_ratio,
            "has_price": price_val is not None,
            "rating": prod.get("rating"),
            "url_type": prod.get("url_type"),
            "in_stock": prod.get("in_stock"),
            "garment_main_category": garment.main_category,
            "garment_subcategory": garment.subcategory,
            "garment_cultural_context": garment.cultural_context,
            "garment_formality": garment.formality,
            "occasion": spec.occasion,
            "style": spec.style or garment.style,
            "profile_available": bool(profile.has_any_profile),
            "alternatives_offset": alternatives_offset,
            "ranking_model_version": (
                "outfit_intelligence_v2" if use_v2 else "deterministic_v1"
            ),
            "silhouette_compatibility": round(bd.silhouette_compatibility, 2) if bd.silhouette_compatibility is not None else None,
            "fabric_compatibility": round(bd.fabric_compatibility, 2) if bd.fabric_compatibility is not None else None,
            "outfit_compatibility_score": round(bd.outfit_compatibility_score, 2) if bd.outfit_compatibility_score is not None else None,
            "occasion_context_score": round(bd.occasion_context_score, 2) if bd.occasion_context_score is not None else None,
            "personal_preference_score": round(bd.personal_preference_score, 2) if bd.personal_preference_score is not None else None,
            "confidence_score": round(bd.confidence_score, 2) if bd.confidence_score is not None else None,
            "conflict_flags": list(bd.conflict_flags) if bd.conflict_flags else [],
            "visual_embedding_score": visual_sim_map.get(pid) if visual_sim_map else None,
            "visual_embedding_model": (
                "marqo_fashionsiglip_int8_v1" if (visual_sim_map and pid in visual_sim_map) else None
            ),
        }
    _SESSION_SNAPSHOT_CACHE.put_batch(active_session_id, snapshot_batch)

    # 6. Polish presentation & concise evidence-based rationales
    if use_ai_presentation and all_recs:
        presentation, pres_meta = await asyncio.to_thread(
            _enrich_presentation_with_ai,
            garment=garment,
            spec=spec,
            profile_summary=profile_summary,
            all_items=all_recs,
            knowledge_snippet=kb_snippet,
            manager=mgr,
        )
    else:
        presentation = _deterministic_presentation(garment, spec, profile_summary, all_recs)
        pres_meta = {"presentation_provider": "deterministic"}

    ai_meta: Dict[str, Any] = {
        "garment_provider": garment.provider,
        "garment_model": garment.model,
        "garment_fallback_used": garment.fallback_used,
        "intent_provider": spec.provider,
        "intent_model": spec.model,
        "intent_fallback_used": spec.fallback_used,
        "shopping_provider_id": retrieval["provider_id"],
        "shopping_is_live": retrieval["is_live"],
        "retrieval_errors": retrieval["retrieval_errors"],
        "hard_constraint_rejections": rejection_summary,
        "session_exclusions_active_count": len(excluded_ids),
        "session_negative_feedback_count": len(session_neg_ids),
        "candidates_excluded_count": candidates_excluded_count,
        "compatibility_engine_version": "outfit_intelligence_v2" if use_v2 else "baseline_7dim_v1",
        "model1_detector": (garment.visual_representation or {}).get("garment_detector"),
        "model3_enabled": False,
        **model2_meta,
        **pres_meta,
    }

    return MatchRecommendationResponse(
        ok=True,
        session_id=active_session_id,
        garment_analysis=garment,
        styling_spec=spec,
        profile_summary=profile_summary,
        recommendations_by_category=recs_by_category,
        all_recommendations=all_recs,
        search_queries_used=retrieval["search_queries_used"],
        retailer_statuses=retrieval["retailer_statuses"],
        outfit_presentation=presentation,
        whole_outfit_evaluation=whole_outfit_eval,
        recommended_outfits=recommended_outfits,
        knowledge_topics_applied=topics,
        alternatives_offset=alternatives_offset,
        has_more_alternatives=has_more_alternatives or bool(all_recs),
        ai_metadata=ai_meta,
    )


def get_matching_capabilities() -> Dict[str, Any]:
    """Return safe, secret-free runtime capability metadata for Match My Outfit."""
    ml_status: Dict[str, Any] = {}
    try:
        from backend.ml.inference.garment_detector import _DETECTOR_SINGLETON
        from backend.ml.inference.ml_feature_flags import get_ml_models_status
        from backend.ml.inference.visual_matcher import _MATCHER_SINGLETON

        m1_loaded = bool(_DETECTOR_SINGLETON is not None and _DETECTOR_SINGLETON.is_loaded)
        m2_loaded = bool(_MATCHER_SINGLETON is not None and _MATCHER_SINGLETON.is_loaded)
        cache_stats = _MATCHER_SINGLETON.get_cache_stats() if _MATCHER_SINGLETON is not None else None
        ml_status = get_ml_models_status(
            model1_loaded=m1_loaded,
            model2_loaded=m2_loaded,
            cache_summary=cache_stats,
        )
    except Exception:
        ml_status = {"compatibility_engine": {"active_engine": "baseline_7dim_v1", "fallback_available": True}}

    return {
        "ok": True,
        "feature": "match_my_outfit",
        "visual_models": evaluate_visual_model_capabilities(),
        "ml_capabilities": ml_status,
        "supported_feedback_types": [
            "like",
            "dislike",
            "save_outfit",
            "choose_preferred_outfit",
            "request_alternatives",
            "reject_recommendation",
            "fit_comfort_mismatch",
            "color_style_unsuitable",
        ],
    }
