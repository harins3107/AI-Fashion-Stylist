"""
Production Promotion Gate for Model 3 (Personalised Compatibility Ranker).

Enforces strict non-negotiable criteria before ANY learned ranker may be promoted
out of offline benchmarking into production Match My Outfit ranking.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List


@dataclass(frozen=True)
class PromotionGateThresholds:
    min_genuine_feedback_events: int = 300
    min_distinct_sessions: int = 50
    min_distinct_users: int = 15
    min_ndcg5_lift: float = 0.015
    min_pr_auc_lift: float = 0.015
    require_zero_leakage: bool = True
    require_hard_constraints_intact: bool = True


def evaluate_promotion_gate(
    *,
    is_synthetic: bool,
    genuine_feedback_events: int,
    distinct_sessions: int,
    distinct_users: int,
    leakage_audit_passed: bool,
    hard_constraints_verified: bool,
    model_test_ndcg5: float,
    baseline_test_ndcg5: float,
    model_test_pr_auc: float,
    baseline_test_pr_auc: float,
    thresholds: PromotionGateThresholds = PromotionGateThresholds(),
) -> Dict[str, Any]:
    """Return an explicit, auditable PASS/BLOCKED decision for production promotion."""
    blocking_reasons: List[str] = []

    if is_synthetic:
        blocking_reasons.append(
            "SYNTHETIC_DATA_ONLY: Model was trained/evaluated on synthetic test fixtures; "
            "synthetic data can never be promoted to production or reported as real-world accuracy."
        )
    if genuine_feedback_events < thresholds.min_genuine_feedback_events:
        blocking_reasons.append(
            f"INSUFFICIENT_REAL_FEEDBACK: {genuine_feedback_events} genuine events with valid "
            f"feature_snapshot < {thresholds.min_genuine_feedback_events} required."
        )
    if distinct_sessions < thresholds.min_distinct_sessions:
        blocking_reasons.append(
            f"INSUFFICIENT_SESSION_DIVERSITY: {distinct_sessions} distinct sessions < "
            f"{thresholds.min_distinct_sessions} required."
        )
    if distinct_users < thresholds.min_distinct_users:
        blocking_reasons.append(
            f"INSUFFICIENT_USER_DIVERSITY: {distinct_users} distinct users < "
            f"{thresholds.min_distinct_users} required."
        )
    if thresholds.require_zero_leakage and not leakage_audit_passed:
        blocking_reasons.append("LEAKAGE_AUDIT_FAILED: User, session, or target leakage detected.")
    if thresholds.require_hard_constraints_intact and not hard_constraints_verified:
        blocking_reasons.append("HARD_CONSTRAINTS_UNVERIFIED: Deterministic hard-constraint filter check failed.")

    ndcg_lift = round(model_test_ndcg5 - baseline_test_ndcg5, 4)
    pr_lift = round(model_test_pr_auc - baseline_test_pr_auc, 4)

    if ndcg_lift < thresholds.min_ndcg5_lift:
        blocking_reasons.append(
            f"INSUFFICIENT_NDCG5_LIFT: {ndcg_lift:+.4f} < {thresholds.min_ndcg5_lift:+.4f} over deterministic baseline."
        )
    if pr_lift < thresholds.min_pr_auc_lift:
        blocking_reasons.append(
            f"INSUFFICIENT_PR_AUC_LIFT: {pr_lift:+.4f} < {thresholds.min_pr_auc_lift:+.4f} over deterministic baseline."
        )

    approved = len(blocking_reasons) == 0
    return {
        "promotion_approved": approved,
        "status": "ELIGIBLE_FOR_REVIEW" if approved else "PROMOTION_BLOCKED",
        "production_flag_default": False,
        "thresholds": asdict(thresholds),
        "observed": {
            "is_synthetic": is_synthetic,
            "genuine_feedback_events": genuine_feedback_events,
            "distinct_sessions": distinct_sessions,
            "distinct_users": distinct_users,
            "leakage_audit_passed": leakage_audit_passed,
            "hard_constraints_verified": hard_constraints_verified,
            "ndcg5_lift_vs_baseline": ndcg_lift,
            "pr_auc_lift_vs_baseline": pr_lift,
        },
        "blocking_reasons": blocking_reasons,
    }
