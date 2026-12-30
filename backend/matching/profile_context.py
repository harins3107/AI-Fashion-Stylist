"""
Phase 2 — Personal Profile Integration for Match My Outfit.

Reuses the existing `UserProfileContext` and `fetch_user_profile_context_from_supabase`
from `backend/shopping/` without duplicating any CV or biometric analysis pipelines.

Principles:
- Never requests additional photographs when existing profile data is sufficient.
- Never imposes restrictive rules based on body shape or skin tone; always treats
  profile attributes as optional, user-overridable suggestions.
- Handles missing profile analysis gracefully without crashing or blocking matching.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from backend.core.auth import validate_supabase_token
from backend.shopping.models import UserProfileContext
from backend.shopping.service import fetch_user_profile_context_from_supabase


@dataclass
class ExtendedPersonalProfile:
    """Wraps existing UserProfileContext with additional non-restrictive preference signals."""

    base: UserProfileContext = field(default_factory=UserProfileContext)
    preferred_retailers: List[str] = field(default_factory=list)
    comfort_preferences: List[str] = field(default_factory=list)
    disliked_colors: List[str] = field(default_factory=list)
    preferred_occasions: List[str] = field(default_factory=list)

    @property
    def has_any_profile(self) -> bool:
        b = self.base
        return bool(
            b.skin_tone_category
            or b.undertone_code
            or b.palette_name
            or b.palette_core_colors
            or b.face_shape
            or b.body_proportion
            or b.preferred_styles
            or b.favorite_colors
            or b.fit_preferences
            or b.clothing_sizes
            or self.preferred_retailers
            or self.comfort_preferences
        )

    def to_guidance_summary(self) -> Dict[str, Any]:
        """Return a safe, concise summary of profile signals applied as gentle suggestions."""
        b = self.base
        signals_present: List[str] = []
        suggestions: List[str] = []

        if b.skin_tone_category or b.undertone_code or b.palette_name:
            signals_present.append("skin_tone_palette")
            palette_desc = b.palette_name or f"{b.undertone_code or 'balanced'} undertone"
            suggestions.append(
                f"Colour harmony optionally references your {palette_desc} palette (overridable by your request)."
            )

        if b.body_proportion or b.fit_preferences:
            signals_present.append("body_and_fit")
            fit_text = ", ".join(b.fit_preferences) if b.fit_preferences else "balanced drape"
            suggestions.append(
                f"Silhouette & fit suggestions favour {fit_text} based on your preferences—never rigid restrictions."
            )

        if b.face_shape:
            signals_present.append("face_proportion")
            suggestions.append(
                f"Neckline & earring scale suggestions gently consider your {b.face_shape} face proportions."
            )

        if b.preferred_styles:
            signals_present.append("preferred_styles")
        if b.clothing_sizes:
            signals_present.append("sizes")
        if self.preferred_retailers:
            signals_present.append("preferred_retailers")
        if self.comfort_preferences:
            signals_present.append("comfort_preferences")

        return {
            "profile_available": self.has_any_profile,
            "signals_applied": signals_present,
            "skin_tone_category": b.skin_tone_category,
            "undertone_code": b.undertone_code,
            "palette_name": b.palette_name,
            "palette_core_colors": [c.get("name") for c in b.palette_core_colors if isinstance(c, dict) and c.get("name")][:8],
            "face_shape": b.face_shape,
            "body_proportion": b.body_proportion,
            "preferred_styles": list(b.preferred_styles),
            "favorite_colors": list(b.favorite_colors),
            "fit_preferences": list(b.fit_preferences),
            "clothing_sizes": dict(b.clothing_sizes),
            "budget_tier": b.budget_tier,
            "preferred_retailers": list(self.preferred_retailers),
            "comfort_preferences": list(self.comfort_preferences),
            "suggestions": suggestions,
            "additional_photos_required": False,
            "override_note": (
                "All profile attributes are advisory suggestions. Your explicit styling request and "
                "customisations always take precedence."
            ),
        }


def resolve_personal_profile(
    *,
    raw_user_context: Optional[Dict[str, Any]] = None,
    auth_header: Optional[str] = None,
) -> ExtendedPersonalProfile:
    """
    Resolve personal profile from client-provided context (from frontend Profile/Analysis state)
    or directly from Supabase when an authenticated Bearer token is provided.
    Reuses existing `fetch_user_profile_context_from_supabase` without duplicating queries.
    """
    if raw_user_context and isinstance(raw_user_context, dict):
        # Support both ShoppingProfileContext keys and StylistContext keys gracefully
        skin_obj = raw_user_context.get("skin_tone") if isinstance(raw_user_context.get("skin_tone"), dict) else {}
        base = UserProfileContext(
            user_id=raw_user_context.get("user_id"),
            skin_tone_category=raw_user_context.get("skin_tone_category") or skin_obj.get("shade"),
            undertone_code=raw_user_context.get("undertone_code") or skin_obj.get("undertone"),
            palette_name=raw_user_context.get("palette_name") or skin_obj.get("palette_name"),
            palette_core_colors=raw_user_context.get("palette_core_colors") or [],
            palette_avoid_colors=raw_user_context.get("palette_avoid_colors") or [],
            face_shape=raw_user_context.get("face_shape"),
            body_proportion=raw_user_context.get("body_proportion") or raw_user_context.get("body_type"),
            preferred_styles=list(raw_user_context.get("preferred_styles") or []),
            favorite_colors=list(raw_user_context.get("favorite_colors") or []),
            clothing_sizes=dict(raw_user_context.get("clothing_sizes") or {}),
            fit_preferences=list(raw_user_context.get("fit_preferences") or []),
            budget_tier=str(raw_user_context.get("budget_tier") or "mid"),
            wardrobe_categories=list(raw_user_context.get("wardrobe_categories") or []),
        )
        return ExtendedPersonalProfile(
            base=base,
            preferred_retailers=list(raw_user_context.get("preferred_retailers") or []),
            comfort_preferences=list(raw_user_context.get("comfort_preferences") or []),
            disliked_colors=list(raw_user_context.get("disliked_colors") or []),
            preferred_occasions=list(raw_user_context.get("preferred_occasions") or []),
        )

    if auth_header:
        verified_user = validate_supabase_token(auth_header)
        if verified_user and verified_user.get("id"):
            base = fetch_user_profile_context_from_supabase(verified_user["id"], auth_header)
            return ExtendedPersonalProfile(base=base)

    return ExtendedPersonalProfile(base=UserProfileContext())
