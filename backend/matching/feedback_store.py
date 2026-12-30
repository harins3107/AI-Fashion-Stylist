"""
Phase 8 — Structured User Feedback Storage for Match My Outfit.

Stores explicit user feedback (like, dislike, request_alternatives,
fit_comfort_mismatch, color_style_unsuitable) cleanly in JSON storage
with user/session isolation. Does NOT automatically fine-tune any ML model.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from backend.core.config import get_settings
from backend.matching.models import MatchFeedbackRecord

VALID_DATA_ENVIRONMENTS = frozenset({"production", "test", "synthetic"})
VALID_SIGNAL_TYPES = frozenset({"explicit_user_feedback"})

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+?\d{1,3}[\s-]?)?(?:\d[\s-]?){10,12}(?!\d)")
_TOKEN_RE = re.compile(r"\b(?:Bearer\s+[A-Za-z0-9._-]+|AIza[0-9A-Za-z_-]{20,}|sk-[A-Za-z0-9]{16,})\b")
_FORBIDDEN_META_KEYS = frozenset(
    {
        "authorization",
        "token",
        "access_token",
        "refresh_token",
        "api_key",
        "password",
        "email",
        "phone",
        "image",
        "image_data_url",
        "raw_image",
        "ip_address",
        "user_agent",
    }
)
MAX_STORED_FEEDBACK_RECORDS = 10000
ALT_DEDUP_WINDOW_SECONDS = 10.0

VALID_FEEDBACK_TYPES = frozenset(
    {
        "like",
        "dislike",
        "save_outfit",
        "choose_preferred_outfit",
        "request_alternatives",
        "reject_recommendation",
        "fit_comfort_mismatch",
        "color_style_unsuitable",
    }
)

NEGATIVE_FEEDBACK_TYPES = frozenset(
    {
        "dislike",
        "reject_recommendation",
        "fit_comfort_mismatch",
        "color_style_unsuitable",
    }
)

POSITIVE_FEEDBACK_TYPES = frozenset(
    {
        "like",
        "save_outfit",
        "choose_preferred_outfit",
    }
)

SEVEN_COMPATIBILITY_DIMENSIONS = (
    "color_harmony",
    "style_compatibility",
    "occasion_compatibility",
    "visual_compatibility",
    "personal_profile_fit",
    "user_preferences",
    "budget_availability",
)

FEATURE_SNAPSHOT_SCHEMA_VERSION = "1.1"


def sanitize_reason_text(raw: Optional[str]) -> Optional[str]:
    """Trim and redact accidental PII (emails, phone numbers, tokens) from user notes."""
    if not raw or not isinstance(raw, str):
        return None
    cleaned = raw.strip()
    if not cleaned:
        return None
    cleaned = _EMAIL_RE.sub("[redacted-email]", cleaned)
    cleaned = _PHONE_RE.sub("[redacted-phone]", cleaned)
    cleaned = _TOKEN_RE.sub("[redacted-secret]", cleaned)
    return cleaned[:400]


def sanitize_metadata(raw: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Strip sensitive/PII or oversized fields from optional feedback metadata."""
    if not isinstance(raw, dict):
        return {}
    clean: Dict[str, Any] = {}
    for k, v in raw.items():
        key = str(k).strip()
        if not key or key.lower() in _FORBIDDEN_META_KEYS:
            continue
        if isinstance(v, str):
            clean[key] = sanitize_reason_text(v) if len(v) <= 500 else sanitize_reason_text(v[:500])
        elif isinstance(v, (int, float, bool)) or v is None:
            clean[key] = v
        elif isinstance(v, list):
            clean[key] = [
                sanitize_reason_text(x) if isinstance(x, str) else x
                for x in v[:25]
                if isinstance(x, (str, int, float, bool))
            ]
        elif isinstance(v, dict):
            nested = {
                str(nk): nv
                for nk, nv in v.items()
                if str(nk).lower() not in _FORBIDDEN_META_KEYS
                and isinstance(nv, (str, int, float, bool, type(None)))
            }
            if nested:
                clean[key] = nested
    return clean


def is_genuine_production_record(record: Dict[str, Any]) -> bool:
    """
    Strictly distinguish genuine production explicit user feedback from test/synthetic data.
    Legacy records lacking `data_environment`/`signal_type` default to production explicit
    unless marked `is_synthetic=True` inside `feature_snapshot`.
    """
    if not isinstance(record, dict):
        return False
    env = str(record.get("data_environment") or "production").strip().lower()
    if env != "production":
        return False
    sig = str(record.get("signal_type") or "explicit_user_feedback").strip().lower()
    if sig != "explicit_user_feedback":
        return False
    snap = record.get("feature_snapshot")
    if isinstance(snap, dict) and snap.get("is_synthetic", False):
        return False
    return True


def _parse_iso_ts(raw: Optional[str]) -> Optional[datetime]:
    if not raw or not isinstance(raw, str):
        return None
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except Exception:
        return None


def sanitize_feature_snapshot(raw: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """
    Normalize a feedback feature_snapshot dict safely without failing legacy callers.
    Preserves the 7 compatibility dimensions plus ranking/product context for future
    offline learning-to-rank training.
    """
    if not isinstance(raw, dict) or not raw:
        return None

    clean: Dict[str, Any] = {
        "schema_version": str(raw.get("schema_version") or FEATURE_SNAPSHOT_SCHEMA_VERSION),
        "is_synthetic": bool(raw.get("is_synthetic", False)),
    }

    for dim in SEVEN_COMPATIBILITY_DIMENSIONS:
        val = raw.get(dim)
        if val is not None:
            try:
                clean[dim] = round(max(0.0, min(100.0, float(val))), 2)
            except (TypeError, ValueError):
                clean[dim] = None
        else:
            clean[dim] = None

    passthrough_keys = (
        "weights_used",
        "harmony_rule",
        "hard_constraints_passed",
        "visual_embedding_score",
        "visual_embedding_model",
        "rank_position",
        "price",
        "budget_max_inr",
        "price_to_budget_ratio",
        "has_price",
        "rating",
        "url_type",
        "in_stock",
        "garment_main_category",
        "garment_subcategory",
        "garment_cultural_context",
        "garment_formality",
        "occasion",
        "style",
        "profile_available",
        "alternatives_offset",
        "ranking_model_version",
        "silhouette_compatibility",
        "fabric_compatibility",
        "outfit_compatibility_score",
        "occasion_context_score",
        "personal_preference_score",
        "confidence_score",
        "conflict_flags",
        "asin",
        "normalized_url",
        "merged_product_ids",
        "canonical_keys",
        "cultural_domain",
        "styling_intent",
        "required_categories",
        "engine_config",
    )
    for key in passthrough_keys:
        if key in raw:
            clean[key] = raw[key]

    return clean


def sanitize_outfit_snapshot(raw: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Preserve complete outfit recommendation snapshot metadata safely for future evaluation."""
    if not isinstance(raw, dict) or not raw:
        return None
    allowed_keys = (
        "outfit_id",
        "label",
        "engine_version",
        "overall_score",
        "outfit_compatibility_score",
        "occasion_context_score",
        "personal_preference_score",
        "color_harmony_score",
        "silhouette_coordination_score",
        "fabric_coordination_score",
        "pattern_coordination_score",
        "footwear_accessory_score",
        "confidence_score",
        "accessory_impact",
        "hard_constraints_passed",
        "conflicts",
        "strengths",
        "explanation",
        "recommended_combination",
        "total_estimated_price_inr",
    )
    clean = {k: raw[k] for k in allowed_keys if k in raw}
    return clean or None


class MatchFeedbackStore:
    """Thread-safe JSON persistence for structured Match My Outfit user feedback."""

    def __init__(self, storage_path: Optional[Path] = None) -> None:
        self._storage_path = storage_path
        self._lock = threading.Lock()

    @property
    def storage_path(self) -> Path:
        if self._storage_path is not None:
            return self._storage_path
        return get_settings().backend_root / "output" / "matching" / "feedback.json"

    @property
    def backup_path(self) -> Path:
        return self.storage_path.with_suffix(self.storage_path.suffix + ".bak")

    def _read_json_list(self, path: Path) -> Optional[List[Dict[str, Any]]]:
        if not path.exists():
            return None
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            return data if isinstance(data, list) else None
        except Exception:
            return None

    def _read_all_unlocked(self) -> List[Dict[str, Any]]:
        path = self.storage_path
        if not path.exists():
            # If primary was removed/lost unexpectedly but a valid rolling backup exists, do not
            # resurrect intentionally deleted files unless primary is corrupt; return empty cleanly.
            return []

        primary_data = self._read_json_list(path)
        if primary_data is not None:
            return primary_data

        # Corruption recovery: quarantine unreadable primary JSON and restore from .bak if valid
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        corrupt_path = path.with_name(f"{path.name}.corrupt.{stamp}")
        try:
            shutil.copy2(path, corrupt_path)
        except Exception:
            pass

        backup_data = self._read_json_list(self.backup_path)
        if backup_data is not None:
            try:
                self._write_all_unlocked(backup_data, create_backup=False)
            except Exception:
                pass
            return backup_data
        return []

    def _write_all_unlocked(self, records: List[Dict[str, Any]], *, create_backup: bool = True) -> None:
        path = self.storage_path
        path.parent.mkdir(parents=True, exist_ok=True)
        if create_backup and path.exists():
            # Preserve last known valid primary file as rolling backup before replacing
            if self._read_json_list(path) is not None:
                try:
                    tmp_bak = self.backup_path.with_suffix(self.backup_path.suffix + ".tmp")
                    shutil.copy2(path, tmp_bak)
                    os.replace(tmp_bak, self.backup_path)
                except Exception:
                    pass
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        with open(tmp_path, "w", encoding="utf-8") as fh:
            json.dump(records, fh, indent=2)
        os.replace(tmp_path, path)

    def verify_storage_health(self) -> Dict[str, Any]:
        """Return safe diagnostics about feedback persistence without exposing filesystem paths."""
        with self._lock:
            exists = self.storage_path.exists()
            valid = (self._read_json_list(self.storage_path) is not None) if exists else True
            backup_exists = self.backup_path.exists()
            count = len(self._read_json_list(self.storage_path) or []) if (exists and valid) else 0
        return {
            "backend": "local_atomic_json",
            "storage_initialized": exists,
            "primary_json_valid": valid,
            "rolling_backup_present": backup_exists,
            "stored_record_count": count,
            "max_bounded_records": MAX_STORED_FEEDBACK_RECORDS,
            "thread_safe_lock": True,
            "atomic_replace_writes": True,
            "single_instance_pilot_safe": True,
        }

    def _compute_snapshot_status(
        self,
        clean_snapshot: Optional[Dict[str, Any]],
        clean_outfit_snap: Optional[Dict[str, Any]],
    ) -> str:
        if isinstance(clean_snapshot, dict) and all(
            clean_snapshot.get(dim) is not None for dim in SEVEN_COMPATIBILITY_DIMENSIONS
        ):
            return "complete"
        if clean_snapshot or clean_outfit_snap:
            return "partial"
        return "missing"

    def _compute_availability_status(
        self,
        clean_snapshot: Optional[Dict[str, Any]],
        clean_meta: Dict[str, Any],
    ) -> str:
        raw_stock = None
        if isinstance(clean_snapshot, dict) and "in_stock" in clean_snapshot:
            raw_stock = clean_snapshot.get("in_stock")
        elif "in_stock" in clean_meta:
            raw_stock = clean_meta.get("in_stock")
        if raw_stock is True:
            return "in_stock"
        if raw_stock is False:
            return "out_of_stock"
        return "unknown"

    def record_feedback_with_status(
        self,
        *,
        session_id: str,
        user_id: str,
        product_id: str,
        product_title: str,
        target_category: str,
        feedback_type: str,
        retailer_id: Optional[str] = None,
        reason_note: Optional[str] = None,
        garment_category: Optional[str] = None,
        garment_color: Optional[str] = None,
        compatibility_score: Optional[int] = None,
        feature_snapshot: Optional[Dict[str, Any]] = None,
        outfit_id: Optional[str] = None,
        selected_product_ids: Optional[List[str]] = None,
        outfit_snapshot: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        engine_config: Optional[Dict[str, Any]] = None,
        data_environment: str = "production",
        signal_type: str = "explicit_user_feedback",
    ) -> Tuple[MatchFeedbackRecord, bool]:
        """
        Validate, sanitize, deduplicate, and atomically persist an explicit feedback event.
        Returns `(MatchFeedbackRecord, deduplicated_flag)`.
        """
        clean_session = str(session_id or "").strip()
        clean_user = str(user_id or "guest").strip() or "guest"
        clean_pid = str(product_id or "").strip()
        clean_title = str(product_title or "").strip()
        clean_cat = str(target_category or "").strip()
        if not clean_session or not clean_pid or not clean_title or not clean_cat:
            raise ValueError("session_id, product_id, product_title, and target_category are required.")

        ft = str(feedback_type or "").strip().lower()
        if ft not in VALID_FEEDBACK_TYPES:
            raise ValueError(
                f"Invalid feedback_type '{feedback_type}'. Must be one of: {', '.join(sorted(VALID_FEEDBACK_TYPES))}."
            )

        clean_env = str(data_environment or "production").strip().lower()
        if clean_env not in VALID_DATA_ENVIRONMENTS:
            raise ValueError(
                f"Invalid data_environment '{data_environment}'. Must be one of: {', '.join(sorted(VALID_DATA_ENVIRONMENTS))}."
            )

        clean_sig = str(signal_type or "explicit_user_feedback").strip().lower()
        if clean_sig not in VALID_SIGNAL_TYPES:
            raise ValueError("Only explicit_user_feedback is permitted; passive inferred signals are rejected.")

        clean_snapshot = sanitize_feature_snapshot(feature_snapshot)
        clean_outfit_snap = sanitize_outfit_snapshot(outfit_snapshot)
        clean_selected = [str(x).strip() for x in (selected_product_ids or []) if str(x).strip()]
        clean_meta = sanitize_metadata(metadata)
        clean_reason = sanitize_reason_text(reason_note)
        clean_outfit_id = outfit_id.strip() if isinstance(outfit_id, str) and outfit_id.strip() else None
        clean_engine_cfg = (
            dict(engine_config)
            if isinstance(engine_config, dict) and engine_config
            else (
                dict(clean_snapshot["engine_config"])
                if isinstance(clean_snapshot, dict) and isinstance(clean_snapshot.get("engine_config"), dict)
                else None
            )
        )
        snap_status = self._compute_snapshot_status(clean_snapshot, clean_outfit_snap)
        avail_status = self._compute_availability_status(clean_snapshot, clean_meta)
        now_dt = datetime.now(timezone.utc)

        with self._lock:
            records = self._read_all_unlocked()

            # Duplicate & accidental double-submission guard
            for existing in records:
                if (
                    existing.get("user_id") != clean_user
                    or existing.get("session_id") != clean_session
                    or existing.get("feedback_type") != ft
                ):
                    continue

                if ft == "request_alternatives":
                    ex_dt = _parse_iso_ts(existing.get("created_at"))
                    ex_off = (existing.get("metadata") or {}).get("next_offset")
                    new_off = clean_meta.get("next_offset")
                    same_offset = ex_off is not None and new_off is not None and ex_off == new_off
                    within_window = ex_dt is not None and abs((now_dt - ex_dt).total_seconds()) <= ALT_DEDUP_WINDOW_SECONDS
                    if same_offset or within_window:
                        return self._record_from_dict(existing), True
                else:
                    same_target = (
                        existing.get("product_id") == clean_pid
                        and (existing.get("outfit_id") or None) == clean_outfit_id
                    )
                    if same_target:
                        changed = False
                        if clean_reason and not existing.get("reason_note"):
                            existing["reason_note"] = clean_reason
                            changed = True
                        if clean_snapshot and not existing.get("feature_snapshot"):
                            existing["feature_snapshot"] = clean_snapshot
                            existing["snapshot_status"] = self._compute_snapshot_status(
                                clean_snapshot, existing.get("outfit_snapshot")
                            )
                            changed = True
                        if clean_outfit_snap and not existing.get("outfit_snapshot"):
                            existing["outfit_snapshot"] = clean_outfit_snap
                            changed = True
                        if changed:
                            self._write_all_unlocked(records)
                        return self._record_from_dict(existing), True

            rec = MatchFeedbackRecord(
                feedback_id=f"fb-{uuid.uuid4().hex[:10]}",
                session_id=clean_session,
                user_id=clean_user,
                product_id=clean_pid,
                product_title=clean_title,
                target_category=clean_cat,
                retailer_id=retailer_id,
                feedback_type=ft,
                reason_note=clean_reason,
                garment_category=garment_category,
                garment_color=garment_color,
                compatibility_score=compatibility_score,
                feature_snapshot=clean_snapshot,
                outfit_id=clean_outfit_id,
                selected_product_ids=clean_selected,
                outfit_snapshot=clean_outfit_snap,
                metadata=clean_meta,
                signal_type=clean_sig,
                data_environment=clean_env,
                snapshot_status=snap_status,
                product_availability_at_feedback=avail_status,
                engine_config=clean_engine_cfg,
                created_at=now_dt.isoformat(),
            )

            records.insert(0, rec.to_dict())
            self._write_all_unlocked(records[:MAX_STORED_FEEDBACK_RECORDS])

        return rec, False

    @staticmethod
    def _record_from_dict(d: Dict[str, Any]) -> MatchFeedbackRecord:
        return MatchFeedbackRecord(
            feedback_id=str(d.get("feedback_id") or ""),
            session_id=str(d.get("session_id") or ""),
            user_id=str(d.get("user_id") or "guest"),
            product_id=str(d.get("product_id") or ""),
            product_title=str(d.get("product_title") or ""),
            target_category=str(d.get("target_category") or ""),
            retailer_id=d.get("retailer_id"),
            feedback_type=str(d.get("feedback_type") or ""),
            reason_note=d.get("reason_note"),
            garment_category=d.get("garment_category"),
            garment_color=d.get("garment_color"),
            compatibility_score=d.get("compatibility_score"),
            feature_snapshot=d.get("feature_snapshot"),
            outfit_id=d.get("outfit_id"),
            selected_product_ids=list(d.get("selected_product_ids") or []),
            outfit_snapshot=d.get("outfit_snapshot"),
            metadata=dict(d.get("metadata") or {}),
            signal_type=str(d.get("signal_type") or "explicit_user_feedback"),
            data_environment=str(d.get("data_environment") or "production"),
            snapshot_status=str(d.get("snapshot_status") or "missing"),
            product_availability_at_feedback=str(d.get("product_availability_at_feedback") or "unknown"),
            engine_config=d.get("engine_config"),
            created_at=str(d.get("created_at") or datetime.now(timezone.utc).isoformat()),
        )

    def record_feedback(
        self,
        *,
        session_id: str,
        user_id: str,
        product_id: str,
        product_title: str,
        target_category: str,
        feedback_type: str,
        retailer_id: Optional[str] = None,
        reason_note: Optional[str] = None,
        garment_category: Optional[str] = None,
        garment_color: Optional[str] = None,
        compatibility_score: Optional[int] = None,
        feature_snapshot: Optional[Dict[str, Any]] = None,
        outfit_id: Optional[str] = None,
        selected_product_ids: Optional[List[str]] = None,
        outfit_snapshot: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        engine_config: Optional[Dict[str, Any]] = None,
        data_environment: str = "production",
        signal_type: str = "explicit_user_feedback",
    ) -> MatchFeedbackRecord:
        rec, _ = self.record_feedback_with_status(
            session_id=session_id,
            user_id=user_id,
            product_id=product_id,
            product_title=product_title,
            target_category=target_category,
            feedback_type=feedback_type,
            retailer_id=retailer_id,
            reason_note=reason_note,
            garment_category=garment_category,
            garment_color=garment_color,
            compatibility_score=compatibility_score,
            feature_snapshot=feature_snapshot,
            outfit_id=outfit_id,
            selected_product_ids=selected_product_ids,
            outfit_snapshot=outfit_snapshot,
            metadata=metadata,
            engine_config=engine_config,
            data_environment=data_environment,
            signal_type=signal_type,
        )
        return rec

    def delete_feedback(
        self,
        *,
        user_id: str,
        session_id: Optional[str] = None,
    ) -> int:
        """
        Delete stored feedback for privacy compliance.
        Authenticated users may delete all of their own records or a specific session.
        Unauthenticated guests (`user_id == 'guest'`) MUST supply `session_id` so one
        guest cannot delete another guest's records.
        """
        clean_user = str(user_id or "").strip()
        clean_sess = str(session_id or "").strip() or None
        if not clean_user:
            raise ValueError("user_id is required to delete feedback.")
        if clean_user == "guest" and not clean_sess:
            raise ValueError("Guest deletion requires an explicit session_id.")

        with self._lock:
            records = self._read_all_unlocked()
            kept: List[Dict[str, Any]] = []
            removed = 0
            for r in records:
                matches_user = r.get("user_id") == clean_user
                matches_sess = (clean_sess is None) or (r.get("session_id") == clean_sess)
                if matches_user and matches_sess:
                    removed += 1
                else:
                    kept.append(r)
            if removed > 0:
                self._write_all_unlocked(kept)
            return removed

    def list_all_genuine_production_records(
        self,
        *,
        user_id: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Return all genuine production explicit feedback records (excluding test/synthetic)."""
        with self._lock:
            records = self._read_all_unlocked()
        return [
            r
            for r in records
            if is_genuine_production_record(r)
            and (not user_id or r.get("user_id") == user_id)
            and (not session_id or r.get("session_id") == session_id)
        ]

    def list_feedback(
        self,
        *,
        user_id: Optional[str] = None,
        session_id: Optional[str] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        with self._lock:
            records = self._read_all_unlocked()

        filtered = [
            r
            for r in records
            if (not user_id or r.get("user_id") == user_id)
            and (not session_id or r.get("session_id") == session_id)
        ]
        return filtered[: max(1, min(limit, 500))]

    def get_session_exclusions(
        self,
        session_id: str,
        *,
        user_id: Optional[str] = None,
    ) -> Set[str]:
        """Return product IDs explicitly disliked or rejected in this session (isolated by session & optional user)."""
        if not session_id:
            return set()
        with self._lock:
            records = self._read_all_unlocked()

        excluded: Set[str] = set()
        for r in records:
            if r.get("session_id") != session_id:
                continue
            if user_id is not None and r.get("user_id") != user_id:
                continue
            if r.get("feedback_type") not in NEGATIVE_FEEDBACK_TYPES:
                continue
            pid = str(r.get("product_id") or "").strip()
            if pid:
                excluded.add(pid)
            snap = r.get("feature_snapshot")
            if isinstance(snap, dict):
                for mid in snap.get("merged_product_ids") or []:
                    if mid:
                        excluded.add(str(mid).strip())
        return excluded

    def get_session_exclusion_keys(
        self,
        session_id: str,
        *,
        user_id: Optional[str] = None,
    ) -> Set[str]:
        """
        Return canonical identity keys (product_id, merged IDs, ASIN, normalized URL,
        and retailer+title keys) for all disliked/rejected products in this session.
        Strictly scoped to `session_id` (and `user_id` when provided) so unrelated
        sessions or users are never affected.
        """
        if not session_id:
            return set()
        with self._lock:
            records = self._read_all_unlocked()

        keys: Set[str] = set()
        for r in records:
            if r.get("session_id") != session_id:
                continue
            if user_id is not None and r.get("user_id") != user_id:
                continue
            if r.get("feedback_type") not in NEGATIVE_FEEDBACK_TYPES:
                continue

            pid = str(r.get("product_id") or "").strip()
            if pid:
                keys.add(f"id:{pid.lower()}")
                # Extract Amazon ASIN directly from canonical amz_in_<ASIN> IDs if snapshot absent
                if pid.lower().startswith("amz_in_") and len(pid) >= 17:
                    keys.add(f"asin:{pid[7:].upper()}")

            snap = r.get("feature_snapshot")
            if isinstance(snap, dict):
                for mid in snap.get("merged_product_ids") or []:
                    mstr = str(mid or "").strip()
                    if mstr:
                        keys.add(f"id:{mstr.lower()}")
                asin_val = str(snap.get("asin") or "").strip().upper()
                if asin_val:
                    keys.add(f"asin:{asin_val}")
                norm_url = str(snap.get("normalized_url") or "").strip().lower()
                if norm_url:
                    keys.add(f"url:{norm_url}")
                for ck in snap.get("canonical_keys") or []:
                    cstr = str(ck or "").strip().lower()
                    if cstr:
                        keys.add(cstr)
        return keys

    def get_summary(
        self,
        *,
        user_id: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            raw_records = self._read_all_unlocked()

        scoped = [
            r
            for r in raw_records
            if (not user_id or r.get("user_id") == user_id)
            and (not session_id or r.get("session_id") == session_id)
        ]
        genuine = [r for r in scoped if is_genuine_production_record(r)]
        excluded_non_production = len(scoped) - len(genuine)

        counts: Dict[str, int] = {ft: 0 for ft in sorted(VALID_FEEDBACK_TYPES)}
        with_snapshot = 0
        with_outfit_snapshot = 0
        missing_snapshot = 0
        distinct_users: Set[str] = set()
        distinct_authenticated_users: Set[str] = set()
        distinct_sessions: Set[str] = set()
        for r in genuine:
            ft = str(r.get("feedback_type") or "")
            if ft in counts:
                counts[ft] += 1
            snap = r.get("feature_snapshot")
            if isinstance(snap, dict) and all(snap.get(dim) is not None for dim in SEVEN_COMPATIBILITY_DIMENSIONS):
                with_snapshot += 1
            else:
                missing_snapshot += 1
            if isinstance(r.get("outfit_snapshot"), dict) and r["outfit_snapshot"]:
                with_outfit_snapshot += 1
            uid = str(r.get("user_id") or "").strip()
            if uid:
                distinct_users.add(uid)
                if uid != "guest":
                    distinct_authenticated_users.add(uid)
            if r.get("session_id"):
                distinct_sessions.add(str(r["session_id"]))
        return {
            "total_feedback": len(genuine),
            "excluded_non_production_events": excluded_non_production,
            "by_type": counts,
            "trainable_with_feature_snapshot": with_snapshot,
            "missing_or_partial_snapshot": missing_snapshot,
            "with_outfit_snapshot": with_outfit_snapshot,
            "distinct_users": len(distinct_users),
            "distinct_authenticated_users": len(distinct_authenticated_users),
            "distinct_sessions": len(distinct_sessions),
            "meets_ltr_minimum_threshold": (
                with_snapshot >= 300
                and len(distinct_sessions) >= 50
                and len(distinct_users) >= 15
            ),
        }


_DEFAULT_FEEDBACK_STORE: Optional[MatchFeedbackStore] = None


def get_feedback_store() -> MatchFeedbackStore:
    global _DEFAULT_FEEDBACK_STORE
    if _DEFAULT_FEEDBACK_STORE is None:
        _DEFAULT_FEEDBACK_STORE = MatchFeedbackStore()
    return _DEFAULT_FEEDBACK_STORE
