"""
Stage 10 — Genuine Recommendation Quality Monitoring Report Generator.

Reads ONLY genuine production explicit user feedback from `MatchFeedbackStore`
(`backend/output/matching/feedback.json`) and generates:
  - `backend/ml/evaluation/reports/stage10_quality_monitoring_metrics.json`
  - `backend/ml/evaluation/reports/stage10_quality_monitoring_report.md`

Never fabricates feedback, never includes test/synthetic records in real-user metrics,
and always highlights sample sizes and Model 3 promotion-gate blocking criteria.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from backend.matching.feedback_store import get_feedback_store
from backend.matching.quality_monitor import compute_quality_monitoring_report

REPORTS_DIR = Path("backend/ml/evaluation/reports")


def _fmt_pct(val: Any, n: int = 0, min_n: int = 10) -> str:
    if isinstance(val, (int, float)):
        return f"{val:.1f}%"
    if n == 0:
        return "N/A (n=0)"
    return f"Suppressed (n={n} < {min_n})"


def render_markdown_report(report: Dict[str, Any]) -> str:
    ov = report["sample_overview"]
    by_t = report["feedback_counts_by_type"]
    qr = report["quality_rates"]
    sc = report["score_calibration"]
    di = report["data_integrity_and_diversity"]
    gate = report["model3_promotion_gate"]

    lines = [
        "# Stage 10 — Genuine Recommendation Quality Monitoring Report",
        "",
        f"**Generated (UTC):** `{report['generated_at_utc']}`  ",
        f"**Data Source:** `{report['data_source']}`  ",
        f"**Privacy Guarantee:** {report['privacy_notice']}  ",
        f"**Sample Sufficiency:** `{ov['sample_sufficiency']}`",
        "",
        f"> **Interpretation Guardrail:** {ov['interpretation_guardrail']}",
        "",
        "---",
        "",
        "## 1. Current Genuine Feedback Counts",
        "",
        "| Metric | Current Value |",
        "| :--- | :---: |",
        f"| Genuine Production Feedback Events | **{ov['genuine_feedback_events']}** |",
        f"| Excluded Non-Production / Synthetic Events | {ov['excluded_non_production_events']} |",
        f"| Trainable Events (Complete 7-Dim Snapshot) | **{ov['trainable_with_complete_snapshot']}** |",
        f"| Events with Complete Outfit Snapshot | {ov['with_outfit_snapshot']} |",
        f"| Distinct Sessions | **{ov['distinct_sessions']}** |",
        f"| Distinct Users (Total / Authenticated) | **{ov['distinct_users']}** ({ov['distinct_authenticated_users']} authenticated) |",
        f"| Guest Events vs Authenticated Events | {ov['guest_events']} guest / {ov['authenticated_events']} authenticated |",
        "",
        "### Counts by Explicit Feedback Action",
        "",
        "| Feedback Type | Count |",
        "| :--- | :---: |",
    ]
    for ft, cnt in by_t.items():
        lines.append(f"| `{ft}` | {cnt} |")

    ld_n = qr["like_dislike_sample_size"]
    ratio_str = (
        str(qr["like_to_dislike_ratio"])
        if qr.get("like_to_dislike_ratio") is not None
        else ("N/A (n=0)" if ld_n == 0 else f"Suppressed (n={ld_n} < 10)")
    )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 2. Recommendation Quality Rates (Genuine Feedback Only)",
            "",
            "| Measure | Value | Sample Size (`n`) |",
            "| :--- | :---: | :---: |",
            f"| Like / Dislike Ratio | {ratio_str} | {ld_n} |",
            f"| Like Rate (of Like + Dislike) | {_fmt_pct(qr['like_rate_pct'], qr['like_dislike_sample_size'])} | {qr['like_dislike_sample_size']} |",
            f"| Dislike Rate (of Like + Dislike) | {_fmt_pct(qr['dislike_rate_pct'], qr['like_dislike_sample_size'])} | {qr['like_dislike_sample_size']} |",
            f"| Overall Positive Rate (Like + Save + Choose Look) | {_fmt_pct(qr['overall_positive_rate_pct'], qr['explicit_judgment_sample_size'])} | {qr['explicit_judgment_sample_size']} |",
            f"| Save Outfit Share | {_fmt_pct(qr['save_outfit_rate_of_events_pct'], ov['genuine_feedback_events'])} | {ov['genuine_feedback_events']} |",
            f"| Choose Preferred Outfit Share | {_fmt_pct(qr['choose_preferred_outfit_rate_of_events_pct'], ov['genuine_feedback_events'])} | {ov['genuine_feedback_events']} |",
            f"| Explicit Rejection Rate | {_fmt_pct(qr['rejection_rate_of_events_pct'], ov['genuine_feedback_events'])} | {ov['genuine_feedback_events']} |",
            f"| Request Alternatives Share | {_fmt_pct(qr['request_alternatives_rate_of_events_pct'], ov['genuine_feedback_events'])} | {ov['genuine_feedback_events']} |",
            f"| Fit / Comfort Mismatch Rate | {_fmt_pct(qr['fit_comfort_mismatch_rate_pct'], ov['genuine_feedback_events'])} | {ov['genuine_feedback_events']} |",
            f"| Colour / Style Unsuitable Rate | {_fmt_pct(qr['color_style_unsuitable_rate_pct'], ov['genuine_feedback_events'])} | {ov['genuine_feedback_events']} |",
            "",
        ]
    )

    if qr["top_rejection_reasons"]:
        lines.append("### Top Aggregated Rejection Reasons")
        lines.append("")
        for item in qr["top_rejection_reasons"]:
            lines.append(f"- `{item['reason']}`: {item['count']}")
        lines.append("")
    else:
        lines.append("*No user-provided rejection reasons collected yet (`n=0`).*")
        lines.append("")

    lines.extend(
        [
            "---",
            "",
            "## 3. Domain, Category & Score Calibration Breakdown",
            "",
            f"- **Average Compatibility Score (Positive Feedback):** `{sc['avg_score_positive_feedback']}` (`n={sc['positive_score_sample_size']}`)",
            f"- **Average Compatibility Score (Negative Feedback):** `{sc['avg_score_negative_feedback']}` (`n={sc['negative_score_sample_size']}`)",
            f"- **Positive vs Negative Score Gap:** `{sc['score_gap_pos_minus_neg']}`",
            "",
            "### Feedback by Cultural Domain (`indian` / `western` / `fusion`)",
            "",
        ]
    )
    if report["by_cultural_domain"]:
        lines.extend(["| Domain | Sample Size (`n`) | Positive | Negative | Positive Rate | Avg Score |", "| :--- | :---: | :---: | :---: | :---: | :---: |"])
        for dom, st in report["by_cultural_domain"].items():
            lines.append(
                f"| `{dom}` | {st['sample_size']} | {st['positive']} | {st['negative']} | "
                f"{_fmt_pct(st['positive_rate_pct'])} | {st['avg_compatibility_score']} |"
            )
    else:
        lines.append("*No genuine domain feedback collected yet (`n=0`). Synthetic benchmark metrics are intentionally excluded from this report.*")

    lines.extend(
        [
            "",
            "### Data Integrity & Product Diversity",
            "",
            f"- **Snapshot Completeness:** complete={di['snapshot_completeness']['complete']}, "
            f"partial={di['snapshot_completeness']['partial']}, missing={di['snapshot_completeness']['missing']} "
            f"({_fmt_pct(di['snapshot_completeness']['complete_rate_pct'])})",
            f"- **Availability at Feedback Time:** `{json.dumps(di['product_availability_at_feedback'])}`",
            f"- **Distinct Products Rated:** {di['distinct_products_rated']} | **Distinct Retailers:** {di['distinct_retailers_rated']}",
            f"- **Engine Versions Observed:** `{json.dumps(di['by_engine_version'])}`",
            "",
            "---",
            "",
            "## 4. Model 3 Promotion Gate Status",
            "",
            f"- **Status:** **`{gate['status']}`** (`model3_enabled: {gate['model3_enabled']}`, `in_production_path: {gate['in_production_path']}`)",
            f"- **Trainable Genuine Events:** `{gate['progress']['trainable_events']}`",
            f"- **Distinct Sessions:** `{gate['progress']['distinct_sessions']}`",
            f"- **Distinct Users:** `{gate['progress']['distinct_users']}`",
            f"- **Domains Represented:** `{gate['progress']['domains_represented']}`",
            "- **Active Blocking Criteria:**",
        ]
    )
    for reason in gate["blocking_reasons"]:
        lines.append(f"  - {reason}")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    report = compute_quality_monitoring_report(get_feedback_store())
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = REPORTS_DIR / "stage10_quality_monitoring_metrics.json"
    md_path = REPORTS_DIR / "stage10_quality_monitoring_report.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown_report(report), encoding="utf-8")
    ov = report["sample_overview"]
    print(
        f"[STAGE 10 MONITOR] genuine_events={ov['genuine_feedback_events']} "
        f"sessions={ov['distinct_sessions']} users={ov['distinct_users']} "
        f"sufficiency={ov['sample_sufficiency']} gate={report['model3_promotion_gate']['status']}"
    )
    print(f"Saved -> {json_path} & {md_path}")


if __name__ == "__main__":
    main()
