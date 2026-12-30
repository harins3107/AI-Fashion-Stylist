"""
AESTHÉRA AI Stylist Explanation Engine (`backend/aesthera/explainer.py`).

Uses the central `AIModelManager` (Google Gemini primary -> local Ollama backup) to
generate clear, grounded, fashion-expert explanations for:
1. Uploaded inspiration look analysis (detected garments, aesthetic mood, Indian/Western styling cues)
2. Recreated 3-route outfits (`Closest Match`, `Smart Budget`, `Your Version`) including budget trade-offs
3. Individual matched retailer pieces (why each item visually & stylistically fits the look)
4. Actionable styling tips personalized to the user's preferences & style profile.

Never invents products, prices, or links. Falls back cleanly to deterministic evidence-based
explanations if both Gemini and Ollama are unavailable.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional

from backend.ai.base import AIRequest
from backend.ai.model_manager import AIModelManager, get_ai_manager
from backend.ai.ollama_service import _clean_and_parse_garment_json

logger = logging.getLogger("ai_fashion_stylist.aesthera.explainer")


def _deterministic_look_summary(
    items: List[Dict[str, Any]],
    inferred_gender: str,
    inferred_usage: str,
    indian_wear_detected: bool,
) -> Dict[str, Any]:
    pieces_desc = ", ".join(
        f"{it.get('colour', 'neutral')} {it.get('tags', {}).get('pattern', 'solid')} {it.get('category', it.get('part', 'piece'))}"
        for it in items
    )
    moods = sorted({it.get("tags", {}).get("mood", "minimalist") for it in items if it.get("tags")})
    mood_str = " / ".join(moods[:2]) if moods else "refined"
    domain_note = (
        "Detected Indian ethnic styling cues via our Kaggle-trained fashion adapter."
        if indian_wear_detected
        else f"Segmented {len(items)} distinct garment piece{'s' if len(items) != 1 else ''} with SegFormer-B2 and FashionSigLIP."
    )
    return {
        "headline": f"{mood_str.title()} {inferred_usage.title()} Look ({len(items)} Piece{'s' if len(items) != 1 else ''})",
        "summary": (
            f"This {inferred_gender}'s {inferred_usage} inspiration centers on {pieces_desc}. "
            f"{domain_note} Review or tweak any detected category/tag below before recreating the outfit."
        ),
        "aesthetic_notes": [
            f"Dominant mood: {mood_str}",
            f"Detected domain: {'Indian Ethnic' if indian_wear_detected else 'Western / Everyday'}",
            f"Colour palette anchored by {', '.join(dict.fromkeys(it.get('colour', 'neutral') for it in items))}",
        ],
        "ai_provider": "structured_fallback",
        "ai_model": "deterministic",
    }


def explain_analyzed_look(
    *,
    items: List[Dict[str, Any]],
    inferred_gender: str,
    inferred_usage: str,
    indian_wear_detected: bool,
    manager: Optional[AIModelManager] = None,
) -> Dict[str, Any]:
    """Ask Gemini (with Ollama backup) to explain the detected inspiration look."""
    fallback = _deterministic_look_summary(
        items, inferred_gender, inferred_usage, indian_wear_detected
    )

    compact_items = [
        {
            "category": it.get("category"),
            "segformer_part": it.get("part"),
            "colour": it.get("colour"),
            "colour_hex": it.get("colour_hex"),
            "tags": it.get("tags"),
            "indian_wear_upgraded": it.get("indian_wear_upgraded", False),
        }
        for it in items
    ]

    system_prompt = (
        "You are AESTHÉRA, an expert AI Fashion Stylist inside AI-Fashion-Stylist. "
        "Given segmented garment detections from SegFormer-B2 + Marqo-FashionSigLIP + our Indian/Western Kaggle adapter, "
        "write a concise, warm, authoritative styling breakdown of the uploaded inspiration look. "
        "CRITICAL: Never call tailored trousers, blazers, blouses, shirts, or minimalist business wear 'athletic' or 'sportswear'. "
        "Return ONLY valid JSON with keys: "
        '{"headline": string, "summary": string (2-3 sentences), "aesthetic_notes": [string, string, string]}. '
        "Never invent garments not in the input. Never mention raw percentages."
    )
    user_prompt = (
        f"Detected look metadata:\n"
        f"- Inferred gender: {inferred_gender}\n"
        f"- Inferred usage/occasion: {inferred_usage}\n"
        f"- Indian wear detected: {indian_wear_detected}\n"
        f"- Segmented pieces: {json.dumps(compact_items, ensure_ascii=False)}\n"
        "Return ONLY valid JSON."
    )

    try:
        mgr = manager or get_ai_manager()
        resp = mgr.generate(
            AIRequest(
                feature="aesthera_look_explanation",
                prompt=user_prompt,
                system_instruction=system_prompt,
                response_mime_type="application/json",
                temperature=0.35,
                max_output_tokens=320,
            )
        )
        if resp.ok and (resp.parsed_json or resp.content):
            parsed = resp.parsed_json if isinstance(resp.parsed_json, dict) else _clean_and_parse_garment_json(resp.content)[0]
            if isinstance(parsed, dict) and parsed.get("summary"):
                return {
                    "headline": str(parsed.get("headline") or fallback["headline"]),
                    "summary": str(parsed.get("summary")),
                    "aesthetic_notes": [
                        str(n) for n in (parsed.get("aesthetic_notes") or fallback["aesthetic_notes"])[:4]
                    ],
                    "ai_provider": resp.provider,
                    "ai_model": resp.model,
                }
    except Exception as exc:
        logger.warning("AI look explanation fell back to structured summary: %s", exc)

    return fallback


def _deterministic_outfit_explanation(
    *,
    items: List[Dict[str, Any]],
    routes: Dict[str, Any],
    budget_inr: Optional[float],
    preference: str,
    gender: str,
) -> Dict[str, Any]:
    pieces_list = ", ".join(f"{it.get('colour', '')} {it.get('category', '')}".strip() for it in items)
    closest = routes.get("closest")
    smart = routes.get("smart_budget")
    yours = routes.get("your_version")

    closest_txt = (
        f"Closest Match recreates your {pieces_list} look using the highest visually aligned retailer picks "
        f"(estimated total ₹{int(round(closest['total'])):,})."
        if closest
        else "No live products were available for Closest Match under the selected categories."
    )
    smart_txt = (
        f"Smart Budget balances visual fidelity while keeping the full recreated ensemble at "
        f"₹{int(round(smart['total'])):,}"
        + (f" — comfortably inside your ₹{int(round(budget_inr)):,} INR cap." if budget_inr else ".")
        if smart
        else (
            f"No full combination stayed under ₹{int(round(budget_inr)):,}; raise your budget slightly or edit a category to unlock a full Smart Budget look."
            if budget_inr
            else "Set an INR budget to compare cost-optimized outfit trade-offs."
        )
    )
    yours_txt = (
        f"Your Version blends visual similarity with your '{preference}' preference"
        if preference
        else f"Your Version adapts the {gender}'s inspiration look to your personal style profile"
    )
    if yours:
        yours_txt += f" at an estimated total of ₹{int(round(yours['total'])):,}."
    elif budget_inr:
        yours_txt += f", though a slightly higher budget above ₹{int(round(budget_inr)):,} is needed for all slots."

    piece_reasons: Dict[str, str] = {}
    for route_key in ("closest", "smart_budget", "your_version"):
        r = routes.get(route_key)
        if not r:
            continue
        for p in r.get("items", []):
            pid = str(p.get("id") or "")
            if pid and pid not in piece_reasons:
                piece_reasons[pid] = (
                    f"{p.get('match_label', 'Close Match')} for your {p.get('target_category', 'piece')} slot — "
                    f"re-ranked visually via FashionSigLIP from {p.get('source', 'verified retailer')} at {p.get('formatted_price', '')}."
                )

    return {
        "overall_summary": (
            f"AESTHÉRA analyzed your {pieces_list} inspiration with SegFormer-B2, Marqo-FashionSigLIP, and our Kaggle-trained fashion adapter, "
            f"then visually re-ranked live Indian retailer products into three tailored outfit routes."
        ),
        "route_explanations": {
            "closest": closest_txt,
            "smart_budget": smart_txt,
            "your_version": yours_txt,
        },
        "piece_explanations": piece_reasons,
        "styling_tips": [
            "Keep accessories tonal or metallic to anchor the main garment's colour story without visual clutter.",
            "Use the Lock & Swap buttons on individual pieces to fine-tune silhouette balance while watching the live INR total.",
            "Compare Smart Budget against Closest Match to see where swapping a secondary piece saves budget without losing the aesthetic.",
        ],
        "ai_provider": "structured_fallback",
        "ai_model": "deterministic",
    }


def explain_recreated_outfits(
    *,
    items: List[Dict[str, Any]],
    routes: Dict[str, Any],
    budget_inr: Optional[float],
    preference: str,
    gender: str,
    user_context: Optional[Dict[str, Any]] = None,
    customizations: Optional[Dict[str, Any]] = None,
    manager: Optional[AIModelManager] = None,
) -> Dict[str, Any]:
    """
    Generate rich AI Stylist explanations (Gemini primary -> Ollama backup) for the
    recreated AESTHÉRA outfit routes and individual pieces.
    """
    fallback = _deterministic_outfit_explanation(
        items=items,
        routes=routes,
        budget_inr=budget_inr,
        preference=preference,
        gender=gender,
    )

    def _summarize_route(route_obj: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if not route_obj:
            return None
        return {
            "total_inr": round(float(route_obj.get("total", 0)), 0),
            "items": [
                {
                    "id": p.get("id"),
                    "slot": p.get("target_category"),
                    "title": p.get("title"),
                    "price_inr": p.get("price"),
                    "retailer": p.get("source"),
                    "match_label": p.get("match_label"),
                    "verification": p.get("match_verification"),
                }
                for p in route_obj.get("items", [])
            ],
        }

    compact_context = {
        "gender": gender,
        "budget_inr": budget_inr,
        "preference": preference or None,
        "customizations": customizations or {},
        "user_profile": {
            k: v
            for k, v in (user_context or {}).items()
            if k in ("face_shape", "body_type", "skin_tone_category", "undertone", "palette_name", "palette_core_colors", "preferred_styles") and v
        },
        "inspiration_pieces": [
            {
                "category": it.get("category"),
                "colour": it.get("colour"),
                "tags": it.get("tags"),
            }
            for it in items
        ],
        "routes": {
            "closest": _summarize_route(routes.get("closest")),
            "smart_budget": _summarize_route(routes.get("smart_budget")),
            "your_version": _summarize_route(routes.get("your_version")),
        },
    }

    system_prompt = (
        "You are AESTHÉRA, the lead AI Fashion Stylist inside AI-Fashion-Stylist. "
        "Explain the recreated outfit recommendations clearly, warmly, and concretely for the user. "
        "STRICT RULES:\n"
        "1. ONLY reference products, retailers, and INR prices actually provided in the JSON input. NEVER invent products.\n"
        "2. NEVER express similarity as raw percentages (use qualitative terms like 'Close Match' or 'Strong Match').\n"
        "3. Use each item's live `verification` check (actual thumbnail colour, category, pattern, and issues) to be HONEST: "
        "confirm verified matches clearly and transparently mention any partial match trade-offs.\n"
        "4. Explain WHY Closest Match mirrors the inspiration, WHAT trade-off Smart Budget makes to respect the INR budget, "
        "and HOW Your Version reflects the user's preference twist and personal profile (if present).\n"
        "5. Provide a concise 1-sentence reason for each product ID in `piece_explanations`.\n"
        "6. Return ONLY valid JSON matching:\n"
        '{"overall_summary": string, "route_explanations": {"closest": string, "smart_budget": string, "your_version": string}, '
        '"piece_explanations": {"<product_id>": string}, "styling_tips": [string, string, string]}'
    )

    user_prompt = (
        f"Recreated outfit data:\n{json.dumps(compact_context, ensure_ascii=False)}\n"
        "Write the AI stylist explanation as valid JSON only."
    )

    try:
        mgr = manager or get_ai_manager()
        resp = mgr.generate(
            AIRequest(
                feature="aesthera_outfit_explanation",
                prompt=user_prompt,
                system_instruction=system_prompt,
                response_mime_type="application/json",
                temperature=0.4,
                max_output_tokens=700,
            )
        )
        if resp.ok and (resp.parsed_json or resp.content):
            parsed = resp.parsed_json if isinstance(resp.parsed_json, dict) else _clean_and_parse_garment_json(resp.content)[0]
            if isinstance(parsed, dict) and parsed.get("overall_summary"):
                route_exp = parsed.get("route_explanations") or {}
                merged_pieces = dict(fallback["piece_explanations"])
                if isinstance(parsed.get("piece_explanations"), dict):
                    for k, v in parsed["piece_explanations"].items():
                        if v:
                            merged_pieces[str(k)] = str(v)

                tips = parsed.get("styling_tips")
                clean_tips = (
                    [str(t) for t in tips if t][:4]
                    if isinstance(tips, list) and tips
                    else fallback["styling_tips"]
                )
                return {
                    "overall_summary": str(parsed["overall_summary"]),
                    "route_explanations": {
                        "closest": str(route_exp.get("closest") or fallback["route_explanations"]["closest"]),
                        "smart_budget": str(route_exp.get("smart_budget") or fallback["route_explanations"]["smart_budget"]),
                        "your_version": str(route_exp.get("your_version") or fallback["route_explanations"]["your_version"]),
                    },
                    "piece_explanations": merged_pieces,
                    "styling_tips": clean_tips,
                    "ai_provider": resp.provider,
                    "ai_model": resp.model,
                }
    except Exception as exc:
        logger.warning("AI outfit explanation fell back to structured explanation: %s", exc)

    return fallback
