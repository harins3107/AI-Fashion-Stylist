"""
Synthetic Feedback Test-Fixture Generator — STRICTLY FOR PIPELINE VALIDATION ONLY.

WARNING:
- Generates explicitly tagged synthetic MatchFeedbackRecord fixtures (`is_synthetic: True`).
- NEVER writes to `backend/output/matching/feedback.json`.
- NEVER mixed with genuine user feedback.
- NEVER used to claim real-world accuracy or deploy a production model.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

SYNTHETIC_FIXTURE_PATH = Path(
    "backend/ml/datasets/cache/synthetic_fixtures/synthetic_feedback_seed42.json"
)

TARGET_CATEGORIES = ["footwear", "dupatta", "bags", "jewellery", "bottoms", "outerwear"]
GARMENT_CATEGORIES = ["ethnic", "tops", "dresses", "bottoms"]
CULTURAL_CONTEXTS = ["indian", "western", "fusion", "universal"]
HARMONY_RULES = ["balanced", "neutral_accent", "contrast", "monochrome", "analogous"]
RETAILERS = ["amazon_in", "westside", "max_fashion", "meesho", "savana"]
FORMALITIES = ["casual", "smart_casual", "semi_formal", "formal", "festive"]


def generate_synthetic_feedback_fixtures(
    *,
    num_users: int = 40,
    sessions_per_user: int = 5,
    candidates_per_session: int = 12,
    seed: int = 42,
    save_path: Path | None = SYNTHETIC_FIXTURE_PATH,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Create realistic, grouped synthetic MatchFeedbackRecord fixtures matching the exact
    production `feature_snapshot` schema (`schema_version = "1.0"`).
    All records obey `hard_constraints_passed = True` and carry `is_synthetic = True`.
    """
    rng = np.random.default_rng(seed)
    records: List[Dict[str, Any]] = []
    base_time = datetime(2026, 12, 1, 10, 0, 0, tzinfo=timezone.utc)

    pos_count = 0
    neg_breakdown = {
        "dislike": 0,
        "fit_comfort_mismatch": 0,
        "color_style_unsuitable": 0,
        "request_alternatives": 0,
    }

    rec_idx = 0
    for u_idx in range(num_users):
        user_id = f"synth-user-{u_idx:03d}"
        # Per-user latent preference sensitivity (unknown to ranker, creates realistic variance)
        user_price_sensitivity = float(rng.normal(0.0, 0.35))
        user_color_focus = float(rng.normal(0.0, 0.25))
        user_has_profile = bool(rng.random() < 0.65)

        for s_idx in range(sessions_per_user):
            session_id = f"synth-sess-{u_idx:03d}-{s_idx:02d}"
            g_cat = str(rng.choice(GARMENT_CATEGORIES, p=[0.40, 0.25, 0.20, 0.15]))
            cult = "indian" if g_cat == "ethnic" else str(rng.choice(CULTURAL_CONTEXTS, p=[0.20, 0.45, 0.15, 0.20]))
            t_cat = str(rng.choice(TARGET_CATEGORIES))
            harm = str(rng.choice(HARMONY_RULES))
            formality = "festive" if cult == "indian" and rng.random() < 0.65 else str(rng.choice(FORMALITIES))
            budget_max = float(rng.choice([1200.0, 1500.0, 2000.0, 2500.0, 3500.0]))
            occasion = "Festive Cultural Event" if cult == "indian" else str(rng.choice(["Office", "Casual", "Party", "Wedding"]))
            style = str(rng.choice(["Elegant", "Minimalist", "Classic", "Festive", "Chic"]))
            alt_offset = int(rng.choice([0, 0, 0, 1, 2]))

            # Match exact adaptive weight structure from compatibility_engine.py
            raw_w = {
                "color_harmony": 0.24 + (0.05 if harm != "balanced" else 0.0),
                "style_compatibility": 0.16,
                "occasion_compatibility": 0.19,
                "visual_compatibility": 0.12,
                "personal_profile_fit": 0.12 if user_has_profile else 0.0,
                "user_preferences": 0.11 + (0.03 if harm != "balanced" else 0.0),
                "budget_availability": 0.14,
            }
            w_sum = sum(raw_w.values())
            weights = {k: round(v / w_sum, 4) for k, v in raw_w.items()}

            session_candidates: List[Dict[str, Any]] = []
            for c_idx in range(candidates_per_session):
                # 7 compatibility dimensions (0..100), correlated with realistic variance
                c_harm = float(np.clip(rng.normal(75.0, 13.5), 25.0, 99.0))
                s_comp = float(np.clip(rng.normal(73.0, 12.0), 25.0, 99.0))
                o_comp = float(np.clip(rng.normal(74.0, 13.0), 25.0, 99.0))
                v_comp = float(np.clip(rng.normal(71.0, 11.5), 25.0, 98.0))
                p_fit = float(np.clip(rng.normal(72.0, 11.0), 35.0, 98.0)) if user_has_profile else 70.0
                u_pref = float(np.clip(rng.normal(74.0, 12.0), 25.0, 98.0))
                b_avail = float(np.clip(rng.normal(76.0, 12.0), 25.0, 99.0))

                # Realistic missingness in price (~8%) and rating (~15%)
                has_price = bool(rng.random() >= 0.08)
                price_ratio = float(np.clip(rng.beta(3.0, 2.2), 0.18, 0.99)) if has_price else None
                price_val = round(price_ratio * budget_max, 0) if price_ratio is not None else None
                if price_ratio is not None:
                    # Align budget_availability loosely with price_ratio (as in compatibility_engine.py)
                    b_avail = float(np.clip(88.0 - 22.0 * price_ratio + rng.normal(0, 6.0), 30.0, 99.0))

                has_rating = bool(rng.random() >= 0.15)
                rating_val = round(float(np.clip(rng.normal(4.15, 0.45), 2.5, 5.0)), 1) if has_rating else None
                url_type = "direct_product" if rng.random() < 0.78 else "retailer_listing"
                retailer_id = str(rng.choice(RETAILERS, p=[0.32, 0.20, 0.18, 0.18, 0.12]))

                # Optional Model 2 visual embedding similarity signal (present ~70% of synthetic rows)
                has_vis_emb = bool(rng.random() < 0.70)
                vis_emb = round(float(np.clip(rng.normal(0.58 + 0.004 * (v_comp - 70.0), 0.12), 0.10, 0.96)), 4) if has_vis_emb else None

                det_score = (
                    c_harm * weights["color_harmony"]
                    + s_comp * weights["style_compatibility"]
                    + o_comp * weights["occasion_compatibility"]
                    + v_comp * weights["visual_compatibility"]
                    + p_fit * weights["personal_profile_fit"]
                    + u_pref * weights["user_preferences"]
                    + b_avail * weights["budget_availability"]
                )

                # Synthetic non-linear ground-truth utility (for pipeline validation ONLY!):
                # Includes genuine non-linearities the fixed linear baseline under-models:
                # 1. Weakest-link bottleneck penalty (min of color/style/occasion < 58 hurts sharply)
                # 2. Color x Occasion synergy for Indian ethnic festive outfits
                # 3. Price-ratio cliff near budget ceiling (>0.85) + missing price penalty
                # 4. Direct product URL + high rating + visual embedding coherence boost
                # 5. Realistic stochastic user preference noise
                min_core = min(c_harm, s_comp, o_comp)
                bottleneck_pen = -1.35 if min_core < 56.0 else (-0.45 if min_core < 64.0 else 0.25)
                indian_synergy = (
                    0.018 * max(0.0, c_harm - 72.0) * max(0.0, o_comp - 72.0) / 10.0
                    if cult == "indian"
                    else 0.0
                )
                price_term = (
                    (-1.15 - user_price_sensitivity) * max(0.0, price_ratio - 0.78) * 4.5
                    + (0.45 if price_ratio <= 0.65 else 0.0)
                    if price_ratio is not None
                    else -0.55
                )
                rating_term = 0.45 * (rating_val - 3.9) if rating_val is not None else -0.15
                url_term = 0.28 if url_type == "direct_product" else -0.22
                vis_term = 1.4 * (vis_emb - 0.58) if vis_emb is not None else 0.0

                latent_logit = (
                    -1.45
                    + 0.055 * (det_score - 73.5)
                    + (0.025 + 0.015 * user_color_focus) * (c_harm - 74.0)
                    + 0.022 * (u_pref - 74.0)
                    + bottleneck_pen
                    + indian_synergy
                    + price_term
                    + rating_term
                    + url_term
                    + vis_term
                    + float(rng.normal(0.0, 0.85))  # Realistic irreducible preference noise
                )
                prob_like = float(1.0 / (1.0 + np.exp(-latent_logit)))
                is_like = bool(rng.random() < prob_like)

                if is_like:
                    fb_type = "like"
                    pos_count += 1
                else:
                    if c_harm < 62.0 or s_comp < 62.0:
                        fb_type = "color_style_unsuitable"
                    elif u_pref < 62.0 and t_cat == "footwear":
                        fb_type = "fit_comfort_mismatch"
                    elif rng.random() < 0.35:
                        fb_type = "request_alternatives"
                    else:
                        fb_type = "dislike"
                    neg_breakdown[fb_type] += 1

                session_candidates.append(
                    {
                        "det_score": det_score,
                        "fb_type": fb_type,
                        "product_id": f"synth-prod-{u_idx:03d}-{s_idx:02d}-{c_idx:02d}",
                        "retailer_id": retailer_id,
                        "target_category": t_cat,
                        "garment_category": g_cat,
                        "snapshot": {
                            "schema_version": "1.0",
                            "is_synthetic": True,
                            "synthetic_fixture_tag": "SYNTHETIC_VALIDATION_ONLY",
                            "color_harmony": round(c_harm, 2),
                            "style_compatibility": round(s_comp, 2),
                            "occasion_compatibility": round(o_comp, 2),
                            "visual_compatibility": round(v_comp, 2),
                            "personal_profile_fit": round(p_fit, 2),
                            "user_preferences": round(u_pref, 2),
                            "budget_availability": round(b_avail, 2),
                            "weights_used": weights,
                            "harmony_rule": harm,
                            "hard_constraints_passed": True,
                            "visual_embedding_score": vis_emb,
                            "visual_embedding_model": "marqo_siglip_int8_synthetic_fixture" if vis_emb is not None else None,
                            "price": price_val,
                            "budget_max_inr": budget_max,
                            "price_to_budget_ratio": round(price_ratio, 4) if price_ratio is not None else None,
                            "has_price": has_price,
                            "rating": rating_val,
                            "url_type": url_type,
                            "in_stock": True,
                            "garment_main_category": g_cat,
                            "garment_cultural_context": cult,
                            "garment_formality": formality,
                            "occasion": occasion,
                            "style": style,
                            "profile_available": user_has_profile,
                            "alternatives_offset": alt_offset,
                            "ranking_model_version": "deterministic_v1",
                        },
                    }
                )

            # Sort by deterministic score to assign realistic rank_position (EXCLUDED from model features!)
            session_candidates.sort(key=lambda x: x["det_score"], reverse=True)
            for rank_pos, cand in enumerate(session_candidates, start=1):
                cand["snapshot"]["rank_position"] = rank_pos
                created_at = (base_time + timedelta(minutes=rec_idx)).isoformat()
                records.append(
                    {
                        "feedback_id": f"synth-fb-{rec_idx:05d}",
                        "session_id": session_id,
                        "user_id": user_id,
                        "product_id": cand["product_id"],
                        "product_title": f"Synthetic {cand['target_category'].title()} #{rank_pos}",
                        "target_category": cand["target_category"],
                        "retailer_id": cand["retailer_id"],
                        "feedback_type": cand["fb_type"],
                        "reason_note": None,
                        "garment_category": cand["garment_category"],
                        "garment_color": "Synthetic",
                        "compatibility_score": int(round(max(15.0, min(99.0, cand["det_score"])))),
                        "feature_snapshot": cand["snapshot"],
                        "created_at": created_at,
                    }
                )
                rec_idx += 1

    meta = {
        "is_synthetic": True,
        "warning": "SYNTHETIC_VALIDATION_ONLY — Not genuine user feedback; never deploy or claim real-world accuracy.",
        "seed": seed,
        "total_records": len(records),
        "num_users": num_users,
        "num_sessions": num_users * sessions_per_user,
        "candidates_per_session": candidates_per_session,
        "positive_likes": pos_count,
        "positive_rate": round(pos_count / float(max(1, len(records))), 4),
        "negative_breakdown": neg_breakdown,
    }

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(
            json.dumps({"metadata": meta, "records": records}, indent=2),
            encoding="utf-8",
        )

    return records, meta
