"""
Profile-Aware Fashion Ranking Engine
Scores and ranks product candidates against genuine user style profiles:
- Dermatological color harmony (CIELAB, ITA°, undertone, seasonal palette)
- Stated style preferences, favorite colors, and occasions
- Stated budget tier
- Wardrobe coordination
- Non-dogmatic silhouette guidance (strictly avoids claiming perfect fit from body classifications alone)
"""

from typing import List, Dict, Any, Optional
from .models import ProductCandidate, ScoredProduct, UserProfileContext


class ShoppingRankingEngine:
    """
    Ranks fashion product candidates transparently using confirmed profile attributes.
    """

    def rank_products(
        self,
        candidates: List[ProductCandidate],
        context: Optional[UserProfileContext] = None,
    ) -> List[ScoredProduct]:
        if not candidates:
            return []

        if not context:
            # Neutral baseline scoring when no profile is connected
            return [
                ScoredProduct(
                    product=p,
                    match_score=75,
                    match_reason="Curated versatile essential suitable for all-season styling.",
                    match_details={"basis": "baseline_curation"},
                )
                for p in candidates
            ]

        scored: List[ScoredProduct] = []
        for p in candidates:
            score, reason, details = self._score_single_product(p, context)
            scored.append(
                ScoredProduct(
                    product=p,
                    match_score=min(100, max(10, score)),
                    match_reason=reason,
                    match_details=details,
                )
            )

        # Sort descending by match_score, then by product rating if available
        scored.sort(key=lambda s: (s.match_score, s.product.rating or 0), reverse=True)
        return scored

    def _score_single_product(
        self,
        product: ProductCandidate,
        context: UserProfileContext,
    ) -> tuple[int, str, Dict[str, Any]]:
        score = 50  # Starting neutral baseline
        reasons: List[str] = []
        details: Dict[str, Any] = {}

        p_color = (product.color or "").lower()
        p_title = (product.title or "").lower()
        p_desc = (product.description or "").lower()
        full_text = f"{p_title} {p_desc} {p_color}".lower()

        # -------------------------------------------------------------
        # 1. Color Harmony Analysis (up to 30 points)
        # -------------------------------------------------------------
        color_matched = False
        # Check against user's curated seasonal palette core colors
        if context.palette_core_colors:
            for core in context.palette_core_colors:
                core_name = core.get("name", "").lower()
                if core_name and (core_name in full_text or core_name in p_color):
                    score += 25
                    reasons.append(f"Harmonizes with your {context.palette_name or 'seasonal'} palette ({core.get('name')})")
                    details["color_harmony"] = f"Core palette match: {core.get('name')}"
                    color_matched = True
                    break

        # Check against user's undertone (warm vs cool vs neutral)
        if not color_matched and context.undertone_code:
            warm_tones = ["rust", "olive", "terracotta", "mustard", "gold", "tan", "brown", "beige", "maroon", "burgundy"]
            cool_tones = ["blue", "navy", "silver", "lavender", "emerald", "grey", "white"]

            if context.undertone_code == "warm" and any(w in full_text for w in warm_tones):
                score += 18
                reasons.append(f"Warm tone complements your {context.skin_tone_category or ''} complexion and warm undertone")
                details["color_harmony"] = "Warm undertone complement"
                color_matched = True
            elif context.undertone_code == "cool" and any(c in full_text for c in cool_tones):
                score += 18
                reasons.append(f"Cool tone balances your {context.skin_tone_category or ''} complexion and cool undertone")
                details["color_harmony"] = "Cool undertone complement"
                color_matched = True
            elif context.undertone_code == "neutral":
                score += 12
                details["color_harmony"] = "Balanced neutral undertone versatile match"

        # Check against user's stated favorite colors
        if context.favorite_colors:
            for fav in context.favorite_colors:
                if fav.lower() in full_text:
                    score += 10
                    reasons.append(f"Matches your favorite color ({fav})")
                    details["favorite_color"] = fav
                    break

        # Check against avoid colors (gentle score adjustment, respectful note)
        if context.palette_avoid_colors:
            for avoid in context.palette_avoid_colors:
                avoid_name = avoid.get("name", "").lower()
                if avoid_name and (avoid_name in full_text or avoid_name in p_color):
                    score -= 15
                    details["color_note"] = f"Contrasts sharply with {avoid.get('name')}; recommended to pair with neutral layers."
                    break

        # -------------------------------------------------------------
        # 2. Style & Preference Compatibility (up to 20 points)
        # -------------------------------------------------------------
        if context.preferred_styles:
            matched_styles = [s for s in context.preferred_styles if s.lower() in full_text]
            if matched_styles:
                score += 15
                reasons.append(f"Aligns with your {', '.join(matched_styles)} aesthetic")
                details["style_match"] = matched_styles

        # -------------------------------------------------------------
        # 3. Budget Alignment (up to 15 points)
        # -------------------------------------------------------------
        if product.price is not None:
            if context.budget_tier == "budget":
                if product.price <= 999:
                    score += 15
                    details["budget"] = "Value-friendly tier match"
                elif product.price <= 1999:
                    score += 5
            elif context.budget_tier == "mid":
                if 500 <= product.price <= 2999:
                    score += 15
                    details["budget"] = "Mid-tier budget match"
            elif context.budget_tier == "luxury":
                if product.price >= 1500:
                    score += 15
                    details["budget"] = "Premium tier match"

        # -------------------------------------------------------------
        # 4. Wardrobe Coordination (up to 15 points)
        # -------------------------------------------------------------
        if context.wardrobe_categories:
            if product.category == "tops" and "bottoms" in context.wardrobe_categories:
                score += 10
                reasons.append("Coordinates with existing bottoms in your wardrobe capsule")
                details["wardrobe_pairing"] = "Coordinates with your bottoms"
            elif product.category == "bottoms" and "tops" in context.wardrobe_categories:
                score += 10
                reasons.append("Pairs with existing tops in your wardrobe capsule")
                details["wardrobe_pairing"] = "Coordinates with your tops"
            elif product.category in ["bags", "footwear", "jewellery", "accessories"]:
                score += 8
                details["wardrobe_pairing"] = "Versatile finishing piece for capsule looks"

        # -------------------------------------------------------------
        # 5. Non-Dogmatic Silhouette Note
        # (Explicitly avoiding rigid fit claims from body shapes alone)
        # -------------------------------------------------------------
        if context.body_proportion:
            details["silhouette_guidance"] = (
                "Silhouette suggestion based on visual proportions. "
                "Pair according to your personal comfort and preferred drape."
            )

        # Assemble summary explanation
        if reasons:
            final_reason = ". ".join(reasons[:2]) + "."
        else:
            final_reason = "Versatile contemporary piece matching seasonal neutral tones."

        return score, final_reason, details
