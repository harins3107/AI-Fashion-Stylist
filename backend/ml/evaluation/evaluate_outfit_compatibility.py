"""
Stage 6 — Reproducible Complete-Outfit Evaluation Benchmark:
Existing Deterministic 7-Dim Baseline vs. Strengthened Outfit Intelligence Engine (v2).

Also verifies:
- Diversity-aware MMR reranking on a clone-heavy candidate pool
- Hard constraint violation rate (must be 0.0%)
- Missing-attribute confidence calibration
- Optional Model 1 & Model 2 feature-flag default fallback + safe opt-in smoke checks
- CPU latency and peak RAM

DISCLOSURE: Uses `CURATED_EXPERT_TEST_FIXTURES` (NOT genuine user feedback).
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import psutil
from PIL import Image

from backend.matching.compatibility_engine import rank_matching_candidates
from backend.matching.knowledge_base import normalize_color_family
from backend.matching.models import GarmentAnalysisResult, StylingSpecification, UncertainField
from backend.matching.profile_context import ExtendedPersonalProfile
from backend.ml.compatibility.outfit_intelligence import (
    OutfitPiece,
    evaluate_complete_outfit,
    rerank_diverse_candidates,
)
from backend.ml.datasets.curated_outfit_benchmark import (
    CuratedOutfitScenario,
    CuratedOutfitVariant,
    get_curated_outfit_scenarios,
    get_diversity_stress_pool,
)
from backend.ml.inference.garment_detector import get_optional_garment_detector
from backend.ml.inference.ml_feature_flags import get_ml_models_status
from backend.ml.inference.visual_matcher import get_optional_visual_matcher
from backend.ml.resource_guard import capture_resource_snapshot
from backend.shopping.models import ProductCandidate

SEED = 42


def _piece_to_garment_analysis(p: OutfitPiece) -> GarmentAnalysisResult:
    return GarmentAnalysisResult(
        garment_id=p.piece_id,
        source_type="curated_fixture",
        title=p.title,
        main_category=p.category,
        subcategory=p.subcategory,
        primary_color=p.color or "Neutral",
        primary_color_hex=p.color_hex,
        secondary_colors=list(p.secondary_colors),
        pattern=p.pattern or "Solid",
        fabric_appearance=UncertainField(
            value=p.fabric,
            confidence=0.80 if (p.fabric and not p.fabric_uncertain) else 0.40,
            uncertain=p.fabric_uncertain,
        ),
        silhouette=p.silhouette,
        neckline=p.neckline,
        length=p.length,
        embellishments=list(p.embellishments),
        formality=p.formality or "smart_casual",
        style=p.style or "Classic",
        cultural_context=p.cultural_context,
    )


def _piece_to_product_candidate(p: OutfitPiece) -> ProductCandidate:
    return ProductCandidate(
        id=p.piece_id,
        title=p.title,
        retailer="Amazon India",
        retailer_id=p.retailer_id or "amazon_in",
        category=p.category,
        product_url=f"https://www.amazon.in/dp/B0{p.piece_id.upper()[:8]}",
        image_url="",
        price=p.price,
        color=p.color,
        color_hex=p.color_hex,
        rating=p.rating or 4.3,
        in_stock=p.in_stock if p.in_stock is not None else True,
        description=f"{p.fabric or ''} {p.pattern or ''} {p.silhouette or ''} {p.formality or ''}".strip(),
    )


def _score_variant_baseline(
    scenario: CuratedOutfitScenario,
    variant: CuratedOutfitVariant,
) -> Tuple[float, bool, int]:
    """
    Evaluate a complete outfit using the EXISTING deterministic 7-dim engine
    (`rank_matching_candidates` averaged over each companion item independently,
    which is how the current production system operates).
    Returns: (baseline_score, hard_constraints_ok, conflicts_detected_count)
    """
    base_garment = _piece_to_garment_analysis(variant.pieces[0])
    companions = variant.pieces[1:]
    spec = StylingSpecification(
        raw_request=scenario.title,
        required_categories=[c.category for c in companions],
        occasion=scenario.occasion,
        style=scenario.desired_style,
        color_preferences=list(scenario.preferred_colors),
        color_harmony_preference=scenario.harmony_preference,
        budget_max_inr=scenario.budget_max_inr,
        budget_scope="total_outfit" if scenario.budget_max_inr else "per_item",
        comfort_constraints=list(scenario.comfort_constraints),
        excluded_colors=list(scenario.excluded_colors),
    )
    profile = ExtendedPersonalProfile()

    per_item_budget = (
        scenario.budget_max_inr / float(max(1, len(companions)))
        if scenario.budget_max_inr
        else None
    )

    scores: List[float] = []
    rejected_any = False
    for comp in companions:
        cand = _piece_to_product_candidate(comp)
        ranked, rejected = rank_matching_candidates(
            candidates=[cand],
            target_category=comp.category,
            garment=base_garment,
            spec=spec,
            profile=profile,
            per_item_budget_max=per_item_budget,
            limit=1,
        )
        if not ranked:
            rejected_any = True
            scores.append(15.0)
        else:
            scores.append(float(ranked[0].compatibility_score))

    avg_score = sum(scores) / float(max(1, len(scores)))
    if rejected_any:
        avg_score = min(avg_score, 25.0)
    # Existing engine only flags hard-constraint rejections, not whole-outfit conflicts
    return round(avg_score, 2), (not rejected_any), (1 if rejected_any else 0)


def _dcg(rels: Sequence[int]) -> float:
    return float(sum((2**r - 1) / np.log2(i + 2) for i, r in enumerate(rels)))


def _ndcg_list(rels_ordered: Sequence[int]) -> float:
    ideal = sorted(rels_ordered, reverse=True)
    idcg = _dcg(ideal)
    return _dcg(rels_ordered) / idcg if idcg > 0 else 1.0


def _intra_list_diversity(items: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute pairwise attribute dissimilarity (0..1) + unique retailer/color/subcategory ratios."""
    if len(items) < 2:
        return {"ild_score": 0.0, "unique_colors": len(items), "unique_retailers": len(items)}
    sigs = [
        (
            normalize_color_family(str(it.get("color") or "")),
            str(it.get("retailer_id") or "").lower(),
            str(it.get("subcategory") or "").lower(),
        )
        for it in items
    ]
    dists: List[float] = []
    for i in range(len(sigs)):
        for j in range(i + 1, len(sigs)):
            sim = sum(1 for a, b in zip(sigs[i], sigs[j]) if a == b) / 3.0
            dists.append(1.0 - sim)
    return {
        "ild_score": round(float(np.mean(dists)), 4),
        "unique_colors": len({s[0] for s in sigs}),
        "unique_retailers": len({s[1] for s in sigs}),
        "unique_subcategories": len({s[2] for s in sigs}),
        "avg_relevance_score": round(float(np.mean([it["score"] for it in items])), 2),
    }


def run_evaluation() -> Dict[str, Any]:
    res_before = capture_resource_snapshot()
    scenarios = get_curated_outfit_scenarios()

    scenario_reports: List[Dict[str, Any]] = []
    slice_stats: Dict[str, Dict[str, List[float]]] = {}

    base_top1_hits = 0
    v2_top1_hits = 0
    base_pairs_ok = 0
    v2_pairs_ok = 0
    total_pairs = 0
    base_ndcgs: List[float] = []
    v2_ndcgs: List[float] = []

    expected_conflict_variants = 0
    base_conflicts_caught = 0
    v2_conflicts_caught = 0

    hard_violation_expected = 0
    base_hard_leaked = 0
    v2_hard_leaked = 0

    base_latencies_ms: List[float] = []
    v2_latencies_ms: List[float] = []

    complete_conf_list: List[float] = []
    sparse_conf_list: List[float] = []
    accessory_lift_check: Dict[str, Any] = {}

    for sc in scenarios:
        v_rows: List[Dict[str, Any]] = []
        for var in sc.variants:
            t0 = time.perf_counter()
            b_score, b_hc_ok, b_con_cnt = _score_variant_baseline(sc, var)
            base_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            t1 = time.perf_counter()
            v2_eval = evaluate_complete_outfit(
                outfit_id=var.outfit_id,
                pieces=var.pieces,
                occasion=sc.occasion,
                desired_style=sc.desired_style,
                harmony_preference=sc.harmony_preference,
                season_hint=sc.season_hint,
                time_of_day=sc.time_of_day,
                budget_max_inr=sc.budget_max_inr,
                comfort_constraints=sc.comfort_constraints,
                excluded_colors=sc.excluded_colors,
                preferred_colors=sc.preferred_colors,
            )
            v2_latencies_ms.append((time.perf_counter() - t1) * 1000.0)

            if var.expected_conflicts:
                expected_conflict_variants += 1
                if b_con_cnt > 0 or b_score < 62.0:
                    base_conflicts_caught += 1
                if len(v2_eval.conflicts) > 0:
                    v2_conflicts_caught += 1

            if var.expected_hard_violation:
                hard_violation_expected += 1
                if b_hc_ok:
                    base_hard_leaked += 1
                if v2_eval.hard_constraints_passed:
                    v2_hard_leaked += 1

            if sc.scenario_id == "S16_missing_attributes_confidence":
                if "complete" in var.outfit_id:
                    complete_conf_list.append(v2_eval.confidence_score)
                else:
                    sparse_conf_list.append(v2_eval.confidence_score)

            if sc.scenario_id == "S12_neckline_jewellery_metal":
                accessory_lift_check[var.outfit_id] = {
                    "label": var.label,
                    "accessory_impact": v2_eval.accessory_impact,
                    "v2_overall": v2_eval.overall_score,
                    "conflicts": v2_eval.conflicts,
                }

            v_rows.append(
                {
                    "outfit_id": var.outfit_id,
                    "label": var.label,
                    "relevance_grade": var.relevance_grade,
                    "expected_conflicts": var.expected_conflicts,
                    "baseline_score": b_score,
                    "baseline_hard_ok": b_hc_ok,
                    "v2_overall_score": v2_eval.overall_score,
                    "v2_outfit_compatibility": v2_eval.outfit_compatibility_score,
                    "v2_occasion_context": v2_eval.occasion_context_score,
                    "v2_personal_preference": v2_eval.personal_preference_score,
                    "v2_confidence": v2_eval.confidence_score,
                    "v2_hard_ok": v2_eval.hard_constraints_passed,
                    "v2_conflicts": v2_eval.conflicts,
                    "v2_explanation": v2_eval.explanation,
                    "v2_accessory_impact": v2_eval.accessory_impact,
                }
            )

        # Rank variants by baseline vs v2
        b_ordered = sorted(v_rows, key=lambda x: x["baseline_score"], reverse=True)
        v2_ordered = sorted(v_rows, key=lambda x: x["v2_overall_score"], reverse=True)
        max_rel = max(x["relevance_grade"] for x in v_rows)

        b_top1 = 1 if b_ordered[0]["relevance_grade"] == max_rel else 0
        v2_top1 = 1 if v2_ordered[0]["relevance_grade"] == max_rel else 0
        base_top1_hits += b_top1
        v2_top1_hits += v2_top1

        b_ndcg = _ndcg_list([x["relevance_grade"] for x in b_ordered])
        v2_ndcg = _ndcg_list([x["relevance_grade"] for x in v2_ordered])
        base_ndcgs.append(b_ndcg)
        v2_ndcgs.append(v2_ndcg)

        # Pairwise accuracy
        sc_b_ok = 0
        sc_v2_ok = 0
        sc_pairs = 0
        for i in range(len(v_rows)):
            for j in range(len(v_rows)):
                if v_rows[i]["relevance_grade"] > v_rows[j]["relevance_grade"]:
                    sc_pairs += 1
                    total_pairs += 1
                    if v_rows[i]["baseline_score"] > v_rows[j]["baseline_score"]:
                        sc_b_ok += 1
                        base_pairs_ok += 1
                    if v_rows[i]["v2_overall_score"] > v_rows[j]["v2_overall_score"]:
                        sc_v2_ok += 1
                        v2_pairs_ok += 1

        # Score separation margin (ideal minus worst variant)
        ideal_rows = [r for r in v_rows if r["relevance_grade"] == max_rel]
        worst_rows = [r for r in v_rows if r["relevance_grade"] == min(x["relevance_grade"] for x in v_rows)]
        b_margin = round(ideal_rows[0]["baseline_score"] - worst_rows[0]["baseline_score"], 2)
        v2_margin = round(ideal_rows[0]["v2_overall_score"] - worst_rows[0]["v2_overall_score"], 2)

        sl = slice_stats.setdefault(
            sc.domain_slice,
            {"base_top1": [], "v2_top1": [], "base_ndcg": [], "v2_ndcg": [], "base_margin": [], "v2_margin": []},
        )
        sl["base_top1"].append(float(b_top1))
        sl["v2_top1"].append(float(v2_top1))
        sl["base_ndcg"].append(b_ndcg)
        sl["v2_ndcg"].append(v2_ndcg)
        sl["base_margin"].append(b_margin)
        sl["v2_margin"].append(v2_margin)

        scenario_reports.append(
            {
                "scenario_id": sc.scenario_id,
                "title": sc.title,
                "domain_slice": sc.domain_slice,
                "baseline_top1_correct": bool(b_top1),
                "v2_top1_correct": bool(v2_top1),
                "baseline_ndcg": round(b_ndcg, 4),
                "v2_ndcg": round(v2_ndcg, 4),
                "baseline_score_margin": b_margin,
                "v2_score_margin": v2_margin,
                "variants": v_rows,
            }
        )

    # Diversity stress test (Top-6 before vs after MMR)
    div_pool = get_diversity_stress_pool()
    top6_baseline = sorted(div_pool, key=lambda x: x["score"], reverse=True)[:6]
    top6_mmr = rerank_diverse_candidates(div_pool, score_key="score", top_k=6, lambda_relevance=0.72)
    diversity_eval = {
        "baseline_top6": {
            "selected_ids": [x["id"] for x in top6_baseline],
            **_intra_list_diversity(top6_baseline),
        },
        "v2_mmr_top6": {
            "selected_ids": [x["id"] for x in top6_mmr],
            **_intra_list_diversity(top6_mmr),
        },
    }

    # Verify default feature flags & safe fallback for Model 1 and Model 2 (WITHOUT loading weights!)
    dummy_img = Image.new("RGB", (224, 224), color=(190, 175, 155))
    m1_default = get_optional_garment_detector().detect(dummy_img)
    m2_vec_default, m2_meta_default = get_optional_visual_matcher().embed_image(dummy_img)
    # Verify Western-only projection head domain guard on dummy unit vectors
    u_dummy = np.ones(768, dtype=np.float32)
    v_dummy = np.ones(768, dtype=np.float32)
    m2_indian_guard = get_optional_visual_matcher().score_visual_pair(
        u_dummy, v_dummy, cat_a="tops", cat_b="footwear", cultural_context="indian", force_projection_head=True
    )
    m2_western_head = get_optional_visual_matcher().score_visual_pair(
        u_dummy, v_dummy, cat_a="tops", cat_b="footwear", cultural_context="western", force_projection_head=True
    )

    slice_summary = {
        k: {
            "scenarios": len(v["v2_top1"]),
            "baseline_top1_acc": round(float(np.mean(v["base_top1"])), 4),
            "v2_top1_acc": round(float(np.mean(v["v2_top1"])), 4),
            "baseline_ndcg": round(float(np.mean(v["base_ndcg"])), 4),
            "v2_ndcg": round(float(np.mean(v["v2_ndcg"])), 4),
            "baseline_avg_margin": round(float(np.mean(v["base_margin"])), 2),
            "v2_avg_margin": round(float(np.mean(v["v2_margin"])), 2),
        }
        for k, v in slice_stats.items()
    }

    res_after = capture_resource_snapshot()
    summary = {
        "stage": "stage_6_outfit_compatibility_evaluation",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "fixture_disclosure": (
            "CURATED_EXPERT_TEST_FIXTURES — Carefully authored multi-piece outfit test cases "
            "for offline architectural evaluation. NOT genuine user feedback or real-world click accuracy."
        ),
        "seed": SEED,
        "num_scenarios": len(scenarios),
        "num_complete_outfits_evaluated": sum(len(s.variants) for s in scenarios),
        "overall_comparison": {
            "baseline_deterministic_7dim": {
                "top1_coherence_accuracy": round(base_top1_hits / float(len(scenarios)), 4),
                "pairwise_ranking_accuracy": round(base_pairs_ok / float(max(1, total_pairs)), 4),
                "mean_ndcg": round(float(np.mean(base_ndcgs)), 4),
                "avg_ideal_vs_worst_margin": round(float(np.mean([r["baseline_score_margin"] for r in scenario_reports])), 2),
                "conflict_detection_recall": round(base_conflicts_caught / float(max(1, expected_conflict_variants)), 4),
                "hard_constraint_violation_rate": round(base_hard_leaked / float(max(1, hard_violation_expected)), 4),
                "avg_eval_latency_ms": round(float(np.mean(base_latencies_ms)), 3),
            },
            "v2_outfit_intelligence_graph": {
                "top1_coherence_accuracy": round(v2_top1_hits / float(len(scenarios)), 4),
                "pairwise_ranking_accuracy": round(v2_pairs_ok / float(max(1, total_pairs)), 4),
                "mean_ndcg": round(float(np.mean(v2_ndcgs)), 4),
                "avg_ideal_vs_worst_margin": round(float(np.mean([r["v2_score_margin"] for r in scenario_reports])), 2),
                "conflict_detection_recall": round(v2_conflicts_caught / float(max(1, expected_conflict_variants)), 4),
                "hard_constraint_violation_rate": round(v2_hard_leaked / float(max(1, hard_violation_expected)), 4),
                "avg_eval_latency_ms": round(float(np.mean(v2_latencies_ms)), 3),
                "p95_eval_latency_ms": round(float(np.percentile(v2_latencies_ms, 95)), 3),
            },
        },
        "by_domain_slice": slice_summary,
        "diversity_evaluation": diversity_eval,
        "accessory_impact_check": accessory_lift_check,
        "missing_attribute_confidence_check": {
            "complete_outfit_confidence": complete_conf_list[0] if complete_conf_list else None,
            "sparse_outfit_confidence": sparse_conf_list[0] if sparse_conf_list else None,
        },
        "feature_flag_and_fallback_verification": {
            "ml_status_default": get_ml_models_status(),
            "model1_default_call": m1_default,
            "model2_default_call": {"vector_returned": m2_vec_default is not None, **m2_meta_default},
            "model2_indian_projection_head_blocked": not m2_indian_guard["projection_head_applied"],
            "model2_western_projection_head_allowed": bool(m2_western_head["projection_head_applied"]),
        },
        "scenarios": scenario_reports,
        "resources": {
            "before": res_before.to_dict(),
            "after": res_after.to_dict(),
            "peak_rss_mb": round(psutil.Process(os.getpid()).memory_info().rss / (1024**2), 1),
        },
    }

    out_path = Path("backend/ml/evaluation/reports/stage6_outfit_compatibility_eval_seed42.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    b = summary["overall_comparison"]["baseline_deterministic_7dim"]
    v2 = summary["overall_comparison"]["v2_outfit_intelligence_graph"]
    print(f"Saved Stage 6 evaluation report -> {out_path}")
    print("\n=== STAGE 6 OVERALL COMPARISON (16 CURATED SCENARIOS / 36 COMPLETE OUTFITS) ===")
    print(f"  Baseline 7-Dim : Top1={b['top1_coherence_accuracy']:.4f} | Pairwise={b['pairwise_ranking_accuracy']:.4f} | NDCG={b['mean_ndcg']:.4f} | Margin={b['avg_ideal_vs_worst_margin']} | ConflictRecall={b['conflict_detection_recall']:.4f} | HardViol={b['hard_constraint_violation_rate']:.4f} | Lat={b['avg_eval_latency_ms']:.3f}ms")
    print(f"  V2 Graph Engine: Top1={v2['top1_coherence_accuracy']:.4f} | Pairwise={v2['pairwise_ranking_accuracy']:.4f} | NDCG={v2['mean_ndcg']:.4f} | Margin={v2['avg_ideal_vs_worst_margin']} | ConflictRecall={v2['conflict_detection_recall']:.4f} | HardViol={v2['hard_constraint_violation_rate']:.4f} | Lat={v2['avg_eval_latency_ms']:.3f}ms")
    print("\n=== BY DOMAIN SLICE ===")
    print(json.dumps(slice_summary, indent=2))
    print("\n=== DIVERSITY (TOP-6 CLONE POOL) ===")
    print(json.dumps(diversity_eval, indent=2))
    print("\n=== ACCESSORY IMPACT & MISSING-ATTR CONFIDENCE ===")
    print(json.dumps(accessory_lift_check, indent=2))
    print(json.dumps(summary["missing_attribute_confidence_check"], indent=2))
    print("\n=== FEATURE FLAG & GUARD VERIFICATION ===")
    print("Model 1 default:", m1_default["fallback_reason"])
    print("Model 2 default:", m2_meta_default["fallback_reason"])
    print("Model 2 Indian proj head blocked:", summary["feature_flag_and_fallback_verification"]["model2_indian_projection_head_blocked"])
    print("Model 2 Western proj head allowed:", summary["feature_flag_and_fallback_verification"]["model2_western_projection_head_allowed"])
    return summary


if __name__ == "__main__":
    run_evaluation()
