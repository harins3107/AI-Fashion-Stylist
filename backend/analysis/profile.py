"""
Stage 7 — Personal Analysis profile.

Combines face + body analysis into one clean JSON profile.

Either or both parts may be present:
  - face only
  - body only
  - face + body (preferred)

Camera captures and photo uploads already go through analyze_face /
analyze_body; this module only merges their results — it does not
re-implement AI logic.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .body import analyze_body
from .face import analyze_face


def build_person_profile(
    face_result: dict[str, Any] | None = None,
    body_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Merge optional face/body analysis dicts into the final profile schema.

    Example shape:
    {
      "person_detected": true,
      "face_analysis": { ... },
      "body_analysis": { ... }
    }
    """
    face_block = _normalize_face(face_result) if face_result is not None else None
    body_block = _normalize_body(body_result) if body_result is not None else None

    face_ok = bool(face_block and face_block.get("face_detected"))
    body_ok = bool(body_block and body_block.get("person_detected"))

    person_detected = face_ok or body_ok

    profile: dict[str, Any] = {
        "person_detected": person_detected,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "sources": {
            "face": _source_of(face_result) if face_result is not None else None,
            "body": _source_of(body_result) if body_result is not None else None,
        },
        "face_analysis": face_block,
        "body_analysis": body_block,
        "completeness": {
            "has_face": face_ok,
            "has_body": body_ok,
            "complete": face_ok and body_ok,
        },
        "notes": _profile_notes(face_ok, body_ok, face_result, body_result),
        "disclaimer": (
            "AI-assisted visual estimates of proportions in images — "
            "not definitive physical measurements or medical assessments. "
            "Values are normalized relative proportions, not centimetres."
        ),
    }
    return profile


def analyze_person(
    face_image: Any | None = None,
    body_image: Any | None = None,
    output_dir: str | Path | None = None,
    save_name: str | None = None,
    face_output_dir: str | Path | None = None,
    body_output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """
    Run face and/or body analysis, then build the combined profile.

    `face_image` / `body_image` may be a path or BGR ndarray (same as
    analyze_face / analyze_body). Pass None to skip that part.
    """
    if face_image is None and body_image is None:
        raise ValueError("Provide at least a face_image or body_image.")

    out = Path(output_dir) if output_dir else None
    actual_face_output = Path(face_output_dir) if face_output_dir else (out / "face" if out else None)
    actual_body_output = Path(body_output_dir) if body_output_dir else (out / "body" if out else None)

    face_result = None
    body_result = None

    if face_image is not None:
        face_result = analyze_face(
            face_image,
            output_dir=actual_face_output,
            save_name=(f"{save_name}_face" if save_name else None),
        )

    if body_image is not None:
        body_result = analyze_body(
            body_image,
            output_dir=actual_body_output,
            save_name=(f"{save_name}_body" if save_name else None),
        )

    profile = build_person_profile(face_result, body_result)

    # Attach paths to annotated outputs when available
    if face_result and profile.get("face_analysis"):
        if face_result.get("annotated_image_path"):
            profile["face_analysis"]["annotated_image_path"] = face_result.get(
                "annotated_image_path"
            )
        if face_result.get("json_path"):
            profile["face_analysis"]["json_path"] = face_result.get("json_path")
    if body_result and profile.get("body_analysis"):
        if body_result.get("annotated_image_path"):
            profile["body_analysis"]["annotated_image_path"] = body_result.get(
                "annotated_image_path"
            )
        if body_result.get("json_path"):
            profile["body_analysis"]["json_path"] = body_result.get("json_path")

    if out is not None:
        paths = save_person_profile(profile, out, save_name or "person_profile")
        profile["profile_json_path"] = paths.get("json")

    return profile


def save_person_profile(
    profile: dict[str, Any],
    output_dir: str | Path,
    stem: str = "person_profile",
) -> dict[str, str]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / f"{stem}.json"
    profile["profile_json_path"] = str(json_path)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(profile, f, indent=2)
    return {"json": str(json_path)}


def format_person_profile(profile: dict[str, Any]) -> str:
    """
    Format Personal Analysis result with Face and Body as two separate sections.
    """
    lines: list[str] = []
    lines.append("=" * 68)
    lines.append("                     PERSONAL ANALYSIS RESULT")
    lines.append("=" * 68)

    created_at = profile.get("created_at", "N/A")
    completeness = profile.get("completeness", {})
    has_face = completeness.get("has_face", False)
    has_body = completeness.get("has_body", False)
    if has_face and has_body:
        comp_str = "Complete (Face + Body)"
    elif has_face:
        comp_str = "Face Only"
    elif has_body:
        comp_str = "Body Only"
    else:
        comp_str = "Incomplete (No person detected)"

    detected = profile.get("person_detected", False)
    status_str = "Person Detected" if detected else "No Person Detected"
    sources = profile.get("sources", {})
    src_face = sources.get("face") or "none"
    src_body = sources.get("body") or "none"

    lines.append(f"  Profile Created : {created_at}")
    lines.append(f"  Completeness    : {comp_str}")
    lines.append(f"  Overall Status  : {status_str}")
    lines.append(f"  Data Sources    : Face [{src_face}] | Body [{src_body}]")
    lines.append("")

    # ------------------------------------------------------------------
    # SECTION 1: FACE ANALYSIS
    # ------------------------------------------------------------------
    lines.append("-" * 68)
    lines.append("  [SECTION 1] FACE ANALYSIS")
    lines.append("-" * 68)

    face = profile.get("face_analysis")
    if not face:
        lines.append("  Status: Not provided — no face image supplied.")
    elif not face.get("face_detected"):
        lines.append("  Status: Face NOT detected")
        if face.get("error"):
            lines.append(f"  Error : {face['error']}")
        if face.get("warning"):
            lines.append(f"  Warning: {face['warning']}")
    else:
        lines.append("  Status          : Face Detected")
        shape = face.get("face_shape") or {}
        category = shape.get("category", "unknown").capitalize()
        conf = shape.get("confidence")
        conf_str = f"{conf * 100:.1f}%" if conf is not None else "N/A"
        lines.append(f"  Face Shape      : {category} (Confidence: {conf_str})")

        scores = shape.get("scores")
        if scores:
            scores_formatted = ", ".join(
                f"{k.capitalize()}: {v:.2f}" for k, v in scores.items()
            )
            lines.append(f"  Scores          : {scores_formatted}")

        meas = face.get("measurements")
        if meas:
            lines.append("  Key Proportions & Ratios:")
            if "width_height_ratio" in meas:
                lines.append(f"    • Width / Height Ratio       : {meas['width_height_ratio']:.4f}")
            if meas.get("forehead_to_jaw") is not None:
                lines.append(f"    • Forehead-to-Jaw Ratio      : {meas['forehead_to_jaw']:.4f}")
            if meas.get("cheekbone_to_jaw") is not None:
                lines.append(f"    • Cheekbone-to-Jaw Ratio     : {meas['cheekbone_to_jaw']:.4f}")
            if meas.get("forehead_to_cheekbone") is not None:
                lines.append(f"    • Forehead-to-Cheekbone Ratio: {meas['forehead_to_cheekbone']:.4f}")

            lines.append("  Normalized Face Dimensions (relative to Face Height = 1.0):")
            if "face_width" in meas:
                lines.append(f"    • Face Width                 : {meas['face_width']:.4f}")
            if "forehead_width" in meas:
                lines.append(f"    • Forehead Width             : {meas['forehead_width']:.4f}")
            if "cheekbone_width" in meas:
                lines.append(f"    • Cheekbone Width            : {meas['cheekbone_width']:.4f}")
            if "jaw_width" in meas:
                lines.append(f"    • Jaw Width                  : {meas['jaw_width']:.4f}")
            if "chin_jaw_proportion" in meas:
                lines.append(f"    • Chin / Jaw Depth           : {meas['chin_jaw_proportion']:.4f}")

        st = face.get("skin_tone")
        if st and st.get("success"):
            ita_info = st.get("individual_typology_angle") or {}
            lab = st.get("cielab") or {}
            rgb = st.get("representative_rgb") or {}
            und = st.get("undertone") or {}
            lines.append("  Visible Skin-Tone (CIELAB & ITA° Colorimetry):")
            lines.append(f"    • ITA Category               : {ita_info.get('category')} ({ita_info.get('ita_deg')}°)")
            lines.append(f"    • CIELAB Coordinates         : L*={lab.get('L')}, a*={lab.get('a')}, b*={lab.get('b')}")
            lines.append(f"    • Representative Hex Swatch  : {rgb.get('hex')}")
            lines.append(f"    • Indicative Undertone       : {und.get('indicative_undertone')}")

        if face.get("warning"):
            lines.append(f"  Warning         : {face['warning']}")
        if face.get("quality_notes"):
            lines.append(f"  Quality Notes   : {', '.join(face['quality_notes'])}")
        if face.get("annotated_image_path"):
            lines.append(f"  Annotated Image : {face['annotated_image_path']}")
        if face.get("json_path"):
            lines.append(f"  Face JSON       : {face['json_path']}")

    lines.append("")

    # ------------------------------------------------------------------
    # SECTION 2: BODY ANALYSIS
    # ------------------------------------------------------------------
    lines.append("-" * 68)
    lines.append("  [SECTION 2] BODY ANALYSIS")
    lines.append("-" * 68)

    body = profile.get("body_analysis")
    if not body:
        lines.append("  Status: Not provided — no full body image supplied.")
    elif not body.get("person_detected"):
        lines.append("  Status: Full body NOT detected")
        if body.get("error"):
            lines.append(f"  Error : {body['error']}")
        if body.get("warning"):
            lines.append(f"  Warning: {body['warning']}")
    else:
        pose_conf = body.get("pose_confidence")
        pose_str = f"{pose_conf * 100:.1f}%" if pose_conf is not None else "N/A"
        lines.append(f"  Status          : Person Detected (Pose Confidence: {pose_str})")

        prop = body.get("proportion_analysis") or {}
        p_cat = (prop.get("category") or "unknown").replace("_", " ").title()
        sil_cat = (prop.get("silhouette_category") or "unknown").replace("_", " ").title()
        p_conf = prop.get("confidence")
        p_conf_str = f"{p_conf * 100:.1f}%" if p_conf is not None else "N/A"
        s2h = prop.get("visual_shoulder_to_hip") or prop.get("shoulder_to_hip")
        s2h_str = f"{s2h:.4f}" if s2h is not None else "N/A"
        lines.append(f"  Fashion Silhouette : {sil_cat} (Legacy: {p_cat})")
        lines.append(f"  Confidence         : {p_conf_str}")
        lines.append(f"  Visual Sh-to-Hip   : {s2h_str} (Calibrated outer silhouette)")

        ratios = body.get("ratios") or {}
        lines.append("  Key Body Ratios:")
        if ratios.get("shoulder_to_hip") is not None:
            lines.append(f"    • Shoulder-to-Hip Ratio      : {ratios['shoulder_to_hip']:.4f}")
        if ratios.get("torso_to_leg") is not None:
            lines.append(f"    • Torso-to-Leg Ratio         : {ratios['torso_to_leg']:.4f}")
        if ratios.get("waist_to_hip") is not None:
            lines.append(f"    • Waist-to-Hip Ratio (Est.)  : {ratios['waist_to_hip']:.4f}")
        if ratios.get("leg_to_body") is not None:
            lines.append(f"    • Leg-to-Body Ratio          : {ratios['leg_to_body']:.4f}")

        b_meas = body.get("measurements") or {}
        lines.append("  Normalized Dimensions (fraction of image height):")
        for k, label in (
            ("shoulder_width", "Shoulder Width"),
            ("hip_width", "Hip Width"),
            ("torso_length", "Torso Length"),
            ("leg_length", "Leg Length"),
            ("estimated_waist_width", "Estimated Waist Width"),
        ):
            val = b_meas.get(k)
            if val is not None:
                lines.append(f"    • {label:26}: {val:.4f} ({val * 100:.1f}%)")

        if body.get("warning"):
            lines.append(f"  Warning         : {body['warning']}")
        if body.get("quality_notes"):
            lines.append(f"  Quality Notes   : {', '.join(body['quality_notes'])}")
        if body.get("annotated_image_path"):
            lines.append(f"  Annotated Image : {body['annotated_image_path']}")
        if body.get("json_path"):
            lines.append(f"  Body JSON       : {body['json_path']}")

    lines.append("")

    # ------------------------------------------------------------------
    # NOTES & SUMMARY
    # ------------------------------------------------------------------
    lines.append("-" * 68)
    lines.append("  NOTES & DISCLAIMER")
    lines.append("-" * 68)
    notes = profile.get("notes") or []
    for note in notes:
        lines.append(f"  • {note}")
    disclaimer = profile.get("disclaimer")
    if disclaimer:
        lines.append(f"  Disclaimer: {disclaimer}")
    if profile.get("profile_json_path"):
        lines.append(f"  Saved Profile JSON : {profile['profile_json_path']}")
    lines.append("=" * 68)

    return "\n".join(lines)


def print_person_profile(profile: dict[str, Any]) -> None:
    """Print the human-readable Personal Analysis screen."""
    print(format_person_profile(profile))


# ---------------------------------------------------------------------------
# Normalization helpers — keep the public profile clean and stable
# ---------------------------------------------------------------------------

def _normalize_face(result: dict[str, Any]) -> dict[str, Any]:
    detected = bool(result.get("face_detected"))
    block: dict[str, Any] = {
        "face_detected": detected,
        "num_faces": result.get("num_faces"),
        "multiple_faces_warning": result.get("multiple_faces_warning", False),
        "warning": result.get("warning"),
        "error": result.get("error"),
        "face_shape": result.get("face_shape"),
        "measurements": _slim_face_measurements(result.get("measurements")),
        "skin_tone": result.get("skin_tone"),
        "quality_notes": result.get("quality_notes") or [],
        "annotated_image_path": result.get("annotated_image_path"),
        "json_path": result.get("json_path"),
        "disclaimer": result.get("disclaimer"),
    }
    if result.get("source"):
        block["source"] = result["source"]
    if result.get("capture_path"):
        block["capture_path"] = result["capture_path"]
    if result.get("upload_path"):
        block["upload_path"] = result["upload_path"]
    return block


def _normalize_body(result: dict[str, Any]) -> dict[str, Any]:
    detected = bool(result.get("person_detected"))
    measurements = result.get("measurements")
    slim_meas = None
    if isinstance(measurements, dict):
        slim_meas = {
            k: measurements.get(k)
            for k in (
                "shoulder_width",
                "hip_width",
                "torso_length",
                "leg_length",
                "estimated_waist_width",
            )
        }
        # Keep normalization + waist notes — important honesty fields
        if "normalization" in measurements:
            slim_meas["normalization"] = measurements["normalization"]
        if "waist_estimation" in measurements:
            slim_meas["waist_estimation"] = measurements["waist_estimation"]

    block: dict[str, Any] = {
        "person_detected": detected,
        "pose_confidence": result.get("pose_confidence"),
        "num_people": result.get("num_people"),
        "multiple_people_warning": result.get("multiple_people_warning", False),
        "warning": result.get("warning"),
        "error": result.get("error"),
        "measurements": slim_meas,
        "ratios": result.get("ratios"),
        "proportion_analysis": result.get("proportion_analysis"),
        "quality_notes": result.get("quality_notes") or [],
        "annotated_image_path": result.get("annotated_image_path"),
        "json_path": result.get("json_path"),
    }
    if result.get("source"):
        block["source"] = result["source"]
    if result.get("capture_path"):
        block["capture_path"] = result["capture_path"]
    if result.get("upload_path"):
        block["upload_path"] = result["upload_path"]
    return block


def _slim_face_measurements(measurements: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(measurements, dict):
        return None
    keep = (
        "face_width",
        "face_height",
        "forehead_width",
        "cheekbone_width",
        "jaw_width",
        "chin_jaw_proportion",
        "width_height_ratio",
        "forehead_to_jaw",
        "cheekbone_to_jaw",
        "forehead_to_cheekbone",
        "normalization",
    )
    return {k: measurements.get(k) for k in keep if k in measurements}


def _source_of(result: dict[str, Any] | None) -> str | None:
    if not result:
        return None
    if result.get("source"):
        return str(result["source"])
    if result.get("capture_path"):
        return "camera"
    if result.get("upload_path"):
        return "upload"
    return "image"


def _profile_notes(
    face_ok: bool,
    body_ok: bool,
    face_result: dict[str, Any] | None,
    body_result: dict[str, Any] | None,
) -> list[str]:
    notes: list[str] = []
    if face_result is None:
        notes.append("No face image provided — face_analysis is null.")
    elif not face_ok:
        notes.append(
            face_result.get("error")
            or "Face was provided but no suitable face was detected."
        )
    if body_result is None:
        notes.append("No body image provided — body_analysis is null.")
    elif not body_ok:
        notes.append(
            body_result.get("error")
            or "Body image was provided but no suitable full body was detected."
        )
    if face_ok and body_ok:
        notes.append("Profile includes both face and body analysis.")
    return notes
