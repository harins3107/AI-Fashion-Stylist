"""
Stage 10 — Genuine Recommendation Quality Monitoring (Aggregated, Privacy-Safe).

Computes real-world recommendation quality metrics strictly from GENUINE
production explicit user feedback stored in `MatchFeedbackStore`.
Never mixes synthetic or test records into real-user metrics, never exposes
private per-user records, and always discloses sample sizes and low-N cautions.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set

from backend.matching.feedback_store import (
    MatchFeedbackStore,
    NEGATIVE_FEEDBACK_TYPES,
    POSITIVE_FEEDBACK_TYPES,
    SEVEN_COMPATIBILITY_DIMENSIONS,
    VALID_FEEDBACK_TYPES,
    get_feedback_store,
    is_genuine_production_record,
)
from backend.ml.models.promotion_gate import PromotionGateThresholds


MIN_SAMPLE_FOR_RATE_DISPLAY = 10
MIN_SAMPLE_FOR_SUBGROUP_RATE = 5


def _safe_rate(num: int, denom: int, *, min_n: int = MIN_SAMPLE_FOR_RATE_DISPLAY) -> Optional[float]:
    """Return percentage ONLY when sample size meets minimum threshold to avoid misleading small-N percentages."""
    if denom <= 0 or denom < min_n:
        return None
    return round(100.0 * num / float(denom), 2)


def _safe_ratio(num: int, denom: int, *, total_n: int, min_n: int = MIN_SAMPLE_FOR_RATE_DISPLAY) -> Optional[float]:
    """Return ratio ONLY when sample size is sufficient and denominator > 0."""
    if total_n < min_n or denom <= 0:
        return None
    return round(num / float(denom), 2)


def _safe_mean(values: List[float]) -> Optional[float]:
    if not values:
        return None
    return round(sum(values) / float(len(values)), 2)


def _infer_domain(rec: Dict[str, Any]) -> str:
    snap = rec.get("feature_snapshot") or {}
    if isinstance(snap, dict):
        dom = str(snap.get("cultural_domain") or "").strip().lower()
        if dom in ("indian", "western", "fusion", "universal"):
            return dom
        style = str(snap.get("style") or "").lower()
        if "fusion" in style or "indo-western" in style:
            return "fusion"
        ctx = str(snap.get("garment_cultural_context") or "").strip().lower()
        if ctx in ("indian", "western", "fusion", "universal"):
            return ctx
    return "unknown"


def compute_quality_monitoring_report(
    store: Optional[MatchFeedbackStore] = None,
) -> Dict[str, Any]:
    """
    Generate an aggregated, privacy-safe quality monitoring report over genuine
    production explicit user feedback only.
    """
    fb_store = store or get_feedback_store()
    with fb_store._lock:
        raw_all = fb_store._read_all_unlocked()

    genuine = [r for r in raw_all if is_genuine_production_record(r)]
    excluded_non_production = len(raw_all) - len(genuine)

    total_n = len(genuine)
    by_type: Dict[str, int] = {ft: 0 for ft in sorted(VALID_FEEDBACK_TYPES)}
    distinct_sessions: Set[str] = set()
    distinct_users: Set[str] = set()
    distinct_auth_users: Set[str] = set()
    distinct_products: Set[str] = set()
    retailer_counts: Counter[str] = Counter()
    reason_counts: Counter[str] = Counter()
    engine_counts: Counter[str] = Counter()
    avail_counts: Counter[str] = Counter()
    snapshot_counts: Counter[str] = Counter()

    guest_events = 0
    auth_events = 0
    trainable_with_snapshot = 0
    with_outfit_snapshot = 0

    pos_scores: List[float] = []
    neg_scores: List[float] = []
    score_buckets: Dict[str, Dict[str, int]] = {
        "<70": {"n": 0, "positive": 0, "negative": 0},
        "70-84": {"n": 0, "positive": 0, "negative": 0},
        "85+": {"n": 0, "positive": 0, "negative": 0},
    }

    domain_stats: Dict[str, Dict[str, Any]] = {}
    category_stats: Dict[str, Dict[str, Any]] = {}

    for r in genuine:
        ft = str(r.get("feedback_type") or "")
        if ft in by_type:
            by_type[ft] += 1

        sid = str(r.get("session_id") or "").strip()
        uid = str(r.get("user_id") or "guest").strip() or "guest"
        pid = str(r.get("product_id") or "").strip()
        if sid:
            distinct_sessions.add(sid)
        distinct_users.add(uid)
        if uid == "guest":
            guest_events += 1
        else:
            auth_events += 1
            distinct_auth_users.add(uid)
        if pid:
            distinct_products.add(pid)

        ret = str(r.get("retailer_id") or "unknown").strip().lower() or "unknown"
        retailer_counts[ret] += 1

        snap = r.get("feature_snapshot") if isinstance(r.get("feature_snapshot"), dict) else None
        out_snap = r.get("outfit_snapshot") if isinstance(r.get("outfit_snapshot"), dict) else None
        if snap and all(snap.get(dim) is not None for dim in SEVEN_COMPATIBILITY_DIMENSIONS):
            trainable_with_snapshot += 1
            snapshot_counts["complete"] += 1
        elif snap or out_snap:
            snapshot_counts["partial"] += 1
        else:
            snapshot_counts["missing"] += 1

        if out_snap:
            with_outfit_snapshot += 1

        avail = str(r.get("product_availability_at_feedback") or "unknown")
        if avail == "unknown" and snap and "in_stock" in snap:
            avail = "in_stock" if snap.get("in_stock") is True else ("out_of_stock" if snap.get("in_stock") is False else "unknown")
        avail_counts[avail] += 1

        eng_cfg = r.get("engine_config") if isinstance(r.get("engine_config"), dict) else {}
        eng_name = str(
            eng_cfg.get("active_engine")
            or (snap.get("ranking_model_version") if snap else None)
            or "unknown"
        )
        engine_counts[eng_name] += 1

        reason = str(r.get("reason_note") or "").strip()
        if reason:
            reason_counts[reason.lower()] += 1

        is_pos = ft in POSITIVE_FEEDBACK_TYPES
        is_neg = ft in NEGATIVE_FEEDBACK_TYPES
        comp_score = r.get("compatibility_score")
        score_f: Optional[float] = None
        if isinstance(comp_score, (int, float)):
            score_f = float(comp_score)
            if is_pos:
                pos_scores.append(score_f)
            elif is_neg:
                neg_scores.append(score_f)
            if is_pos or is_neg:
                bkey = "<70" if score_f < 70.0 else ("70-84" if score_f < 85.0 else "85+")
                score_buckets[bkey]["n"] += 1
                if is_pos:
                    score_buckets[bkey]["positive"] += 1
                else:
                    score_buckets[bkey]["negative"] += 1

        dom = _infer_domain(r)
        ds = domain_stats.setdefault(dom, {"n": 0, "positive": 0, "negative": 0, "scores": []})
        ds["n"] += 1
        if is_pos:
            ds["positive"] += 1
        elif is_neg:
            ds["negative"] += 1
        if score_f is not None:
            ds["scores"].append(score_f)

        cat = str(r.get("target_category") or "unknown").strip().lower() or "unknown"
        cs = category_stats.setdefault(cat, {"n": 0, "positive": 0, "negative": 0, "scores": []})
        cs["n"] += 1
        if is_pos:
            cs["positive"] += 1
        elif is_neg:
            cs["negative"] += 1
        if score_f is not None:
            cs["scores"].append(score_f)

    # Compute sample sufficiency & guardrails
    thresholds = PromotionGateThresholds()
    if total_n == 0:
        sufficiency = "no_data"
        guardrail = (
            "No genuine user feedback has been collected yet (n=0). Do not draw quality "
            "conclusions or consider Model 3 training until genuine pilot feedback is collected."
        )
    elif total_n < 30:
        sufficiency = "insufficient"
        guardrail = (
            f"Very small sample size (n={total_n} < 30). All rates are descriptive only and "
            "statistically unreliable for model decisions."
        )
    elif (
        trainable_with_snapshot < thresholds.min_genuine_feedback_events
        or len(distinct_sessions) < thresholds.min_distinct_sessions
        or len(distinct_users) < thresholds.min_distinct_users
    ):
        sufficiency = "preliminary"
        guardrail = (
            f"Preliminary pilot sample (n={total_n}, trainable={trainable_with_snapshot}/300, "
            f"sessions={len(distinct_sessions)}/50, users={len(distinct_users)}/15). "
            "Useful for directional monitoring, but insufficient for Model 3 promotion."
        )
    else:
        sufficiency = "threshold_met_pending_offline_eval"
        guardrail = (
            "Minimum sample thresholds reached; leakage-free user-disjoint offline evaluation "
            "and demonstrated held-out lift over Outfit Intelligence v2 are still required before any Model 3 review."
        )

    pos_total = sum(by_type[ft] for ft in POSITIVE_FEEDBACK_TYPES)
    neg_total = sum(by_type[ft] for ft in NEGATIVE_FEEDBACK_TYPES)
    judged_total = pos_total + neg_total
    like_dislike_n = by_type["like"] + by_type["dislike"]

    # Format domain & category breakdowns cleanly (suppress rates when subgroup n < MIN_SAMPLE_FOR_SUBGROUP_RATE)
    formatted_domains = {
        dom: {
            "sample_size": v["n"],
            "positive": v["positive"],
            "negative": v["negative"],
            "positive_rate_pct": _safe_rate(
                v["positive"], v["positive"] + v["negative"], min_n=MIN_SAMPLE_FOR_SUBGROUP_RATE
            ),
            "rate_suppressed_small_sample": (v["positive"] + v["negative"]) < MIN_SAMPLE_FOR_SUBGROUP_RATE,
            "avg_compatibility_score": _safe_mean(v["scores"]),
        }
        for dom, v in sorted(domain_stats.items())
    }
    formatted_categories = {
        cat: {
            "sample_size": v["n"],
            "positive": v["positive"],
            "negative": v["negative"],
            "positive_rate_pct": _safe_rate(
                v["positive"], v["positive"] + v["negative"], min_n=MIN_SAMPLE_FOR_SUBGROUP_RATE
            ),
            "rate_suppressed_small_sample": (v["positive"] + v["negative"]) < MIN_SAMPLE_FOR_SUBGROUP_RATE,
            "avg_compatibility_score": _safe_mean(v["scores"]),
        }
        for cat, v in sorted(category_stats.items())
    }
    formatted_buckets = {
        k: {
            "sample_size": v["n"],
            "positive": v["positive"],
            "negative": v["negative"],
            "positive_rate_pct": _safe_rate(v["positive"], v["n"], min_n=MIN_SAMPLE_FOR_SUBGROUP_RATE),
            "rate_suppressed_small_sample": v["n"] < MIN_SAMPLE_FOR_SUBGROUP_RATE,
        }
        for k, v in score_buckets.items()
    }

    # Model 3 promotion gate readiness audit (strictly blocked in Stage 10)
    domains_represented = [d for d in ("indian", "western", "fusion") if domain_stats.get(d, {}).get("n", 0) > 0]
    feedback_diversity_ok = pos_total >= 30 and neg_total >= 30
    blocking_reasons: List[str] = []
    if trainable_with_snapshot < thresholds.min_genuine_feedback_events:
        blocking_reasons.append(
            f"Trainable genuine feedback events {trainable_with_snapshot} < {thresholds.min_genuine_feedback_events}"
        )
    if len(distinct_sessions) < thresholds.min_distinct_sessions:
        blocking_reasons.append(
            f"Distinct sessions {len(distinct_sessions)} < {thresholds.min_distinct_sessions}"
        )
    if len(distinct_users) < thresholds.min_distinct_users:
        blocking_reasons.append(
            f"Distinct users {len(distinct_users)} < {thresholds.min_distinct_users}"
        )
    if not feedback_diversity_ok:
        blocking_reasons.append(
            f"Insufficient positive/negative class balance (positive={pos_total}, negative={neg_total}; need >=30 each)"
        )
    if len(domains_represented) < 2:
        blocking_reasons.append(
            f"Insufficient domain diversity ({len(domains_represented)}/2+ domains among indian/western/fusion)"
        )
    blocking_reasons.append("Offline user-disjoint held-out evaluation vs Outfit Intelligence v2 not yet executed on genuine data")
    blocking_reasons.append("Stage 10 policy: Model 3 training and promotion strictly disabled")

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_source": "genuine_production_explicit_feedback_only",
        "privacy_notice": "Aggregated metrics only; no individual user IDs, session IDs, or private records included.",
        "sample_overview": {
            "genuine_feedback_events": total_n,
            "excluded_non_production_events": excluded_non_production,
            "trainable_with_complete_snapshot": trainable_with_snapshot,
            "with_outfit_snapshot": with_outfit_snapshot,
            "distinct_sessions": len(distinct_sessions),
            "distinct_users": len(distinct_users),
            "distinct_authenticated_users": len(distinct_auth_users),
            "guest_events": guest_events,
            "authenticated_events": auth_events,
            "sample_sufficiency": sufficiency,
            "interpretation_guardrail": guardrail,
        },
        "feedback_counts_by_type": by_type,
        "quality_rates": {
            "min_sample_for_rate_display": MIN_SAMPLE_FOR_RATE_DISPLAY,
            "rates_suppressed_small_sample": total_n < MIN_SAMPLE_FOR_RATE_DISPLAY,
            "explicit_judgment_sample_size": judged_total,
            "like_dislike_sample_size": like_dislike_n,
            "like_to_dislike_ratio": _safe_ratio(by_type["like"], by_type["dislike"], total_n=like_dislike_n),
            "like_rate_pct": _safe_rate(by_type["like"], like_dislike_n),
            "dislike_rate_pct": _safe_rate(by_type["dislike"], like_dislike_n),
            "overall_positive_rate_pct": _safe_rate(pos_total, judged_total),
            "overall_negative_rate_pct": _safe_rate(neg_total, judged_total),
            "save_outfit_rate_of_events_pct": _safe_rate(by_type["save_outfit"], total_n),
            "choose_preferred_outfit_rate_of_events_pct": _safe_rate(by_type["choose_preferred_outfit"], total_n),
            "rejection_rate_of_events_pct": _safe_rate(by_type["reject_recommendation"], total_n),
            "request_alternatives_rate_of_events_pct": _safe_rate(by_type["request_alternatives"], total_n),
            "fit_comfort_mismatch_count": by_type["fit_comfort_mismatch"],
            "fit_comfort_mismatch_rate_pct": _safe_rate(by_type["fit_comfort_mismatch"], total_n),
            "color_style_unsuitable_count": by_type["color_style_unsuitable"],
            "color_style_unsuitable_rate_pct": _safe_rate(by_type["color_style_unsuitable"], total_n),
            "top_rejection_reasons": [
                {"reason": reason, "count": cnt}
                for reason, cnt in reason_counts.most_common(10)
            ],
        },
        "by_cultural_domain": formatted_domains,
        "by_target_category": formatted_categories,
        "score_calibration": {
            "avg_score_positive_feedback": _safe_mean(pos_scores),
            "positive_score_sample_size": len(pos_scores),
            "avg_score_negative_feedback": _safe_mean(neg_scores),
            "negative_score_sample_size": len(neg_scores),
            "score_gap_pos_minus_neg": (
                round(_safe_mean(pos_scores) - _safe_mean(neg_scores), 2)
                if (pos_scores and neg_scores)
                else None
            ),
            "by_score_bucket": formatted_buckets,
        },
        "data_integrity_and_diversity": {
            "storage_health": fb_store.verify_storage_health(),
            "snapshot_completeness": {
                "complete": snapshot_counts.get("complete", 0),
                "partial": snapshot_counts.get("partial", 0),
                "missing": snapshot_counts.get("missing", 0),
                "complete_rate_pct": _safe_rate(snapshot_counts.get("complete", 0), total_n, min_n=1),
            },
            "product_availability_at_feedback": dict(avail_counts),
            "distinct_products_rated": len(distinct_products),
            "distinct_retailers_rated": len([k for k in retailer_counts if k != "unknown"]),
            "by_retailer": dict(retailer_counts),
            "by_engine_version": dict(engine_counts),
        },
        "model3_promotion_gate": {
            "status": "PROMOTION_BLOCKED",
            "model3_enabled": False,
            "in_production_path": False,
            "progress": {
                "trainable_events": f"{trainable_with_snapshot}/{thresholds.min_genuine_feedback_events}",
                "distinct_sessions": f"{len(distinct_sessions)}/{thresholds.min_distinct_sessions}",
                "distinct_users": f"{len(distinct_users)}/{thresholds.min_distinct_users}",
                "domains_represented": domains_represented,
                "positive_negative_balance": {"positive": pos_total, "negative": neg_total},
            },
            "blocking_reasons": blocking_reasons,
        },
    }
