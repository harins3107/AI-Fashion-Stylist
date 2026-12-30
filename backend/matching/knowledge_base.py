"""
Modular Fashion Knowledge Base with Selective Topic Retrieval.

Covers:
- Colour theory & colour harmony
- Fashion categories & Indian/Western styling rules
- Garment silhouettes & fit/proportion guidance (non-dogmatic)
- Fabrics & textures (with visual uncertainty guidance)
- Occasion-based combinations
- Footwear & accessory pairing
- User preference & override precedence rules

Retrieved selectively per request so prompts stay compact, relevant, and token-efficient.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

# Curated color harmony pairings (base color family -> harmony strategy -> harmonious color names)
COLOR_HARMONY_MAP: Dict[str, Dict[str, List[str]]] = {
    "beige": {
        "monochrome": ["cream", "ivory", "oatmeal", "camel", "sand", "champagne", "taupe"],
        "analogous": ["gold", "mustard", "rust", "terracotta", "mocha", "brown", "tan", "peach"],
        "complementary": ["navy", "teal", "emerald", "maroon", "burgundy", "plum", "wine", "forest green"],
        "contrast": ["black", "maroon", "emerald", "navy", "burgundy", "deep red", "royal blue"],
        "neutral_accent": ["gold", "antique gold", "bronze", "rose gold", "tan", "ivory", "maroon"],
    },
    "white": {
        "monochrome": ["ivory", "cream", "off-white", "pearl", "silver"],
        "analogous": ["beige", "pastel pink", "sky blue", "sage", "lavender"],
        "complementary": ["black", "navy", "burgundy", "emerald", "rust", "cobalt", "red"],
        "contrast": ["black", "navy", "red", "emerald", "maroon", "indigo"],
        "neutral_accent": ["tan", "camel", "gold", "silver", "black", "cognac"],
    },
    "black": {
        "monochrome": ["charcoal", "slate", "grey", "jet black", "silver"],
        "analogous": ["navy", "espresso", "burgundy", "plum"],
        "complementary": ["ivory", "white", "gold", "emerald", "crimson", "camel", "blush"],
        "contrast": ["white", "ivory", "gold", "red", "silver", "beige"],
        "neutral_accent": ["gold", "silver", "tan", "camel", "nude", "ivory"],
    },
    "navy": {
        "monochrome": ["sky blue", "indigo", "cobalt", "slate blue", "denim"],
        "analogous": ["teal", "emerald", "lavender", "plum", "grey"],
        "complementary": ["camel", "tan", "mustard", "gold", "rust", "coral", "beige"],
        "contrast": ["ivory", "white", "gold", "coral", "blush", "beige"],
        "neutral_accent": ["tan", "cognac", "silver", "gold", "ivory", "white"],
    },
    "maroon": {
        "monochrome": ["burgundy", "wine", "rose", "blush", "mauve"],
        "analogous": ["rust", "terracotta", "plum", "gold", "brown"],
        "complementary": ["gold", "ivory", "beige", "olive", "sage", "emerald", "cream"],
        "contrast": ["ivory", "gold", "beige", "champagne", "cream"],
        "neutral_accent": ["antique gold", "beige", "ivory", "black", "champagne"],
    },
    "green": {
        "monochrome": ["olive", "sage", "emerald", "mint", "forest green", "pistachio"],
        "analogous": ["teal", "navy", "mustard", "gold", "yellow"],
        "complementary": ["blush", "coral", "maroon", "burgundy", "rust", "terracotta", "gold"],
        "contrast": ["ivory", "gold", "beige", "maroon", "pink"],
        "neutral_accent": ["gold", "tan", "beige", "ivory", "brown", "camel"],
    },
    "pink": {
        "monochrome": ["blush", "rose", "dusty rose", "mauve", "magenta", "berry"],
        "analogous": ["peach", "coral", "lavender", "plum", "burgundy"],
        "complementary": ["sage", "olive", "emerald", "navy", "mint", "gold"],
        "contrast": ["navy", "emerald", "charcoal", "black", "gold"],
        "neutral_accent": ["ivory", "champagne", "rose gold", "silver", "beige", "grey"],
    },
    "blue": {
        "monochrome": ["navy", "sky blue", "cobalt", "denim", "indigo"],
        "analogous": ["teal", "mint", "lavender", "grey", "silver"],
        "complementary": ["tan", "camel", "rust", "terracotta", "mustard", "peach", "gold"],
        "contrast": ["white", "ivory", "camel", "coral", "gold"],
        "neutral_accent": ["white", "silver", "tan", "beige", "black"],
    },
    "red": {
        "monochrome": ["maroon", "crimson", "burgundy", "coral", "blush"],
        "analogous": ["rust", "orange", "gold", "pink", "plum"],
        "complementary": ["ivory", "beige", "black", "gold", "navy", "emerald"],
        "contrast": ["black", "ivory", "gold", "white", "navy"],
        "neutral_accent": ["gold", "beige", "nude", "black", "ivory"],
    },
    "yellow": {
        "monochrome": ["mustard", "gold", "ochre", "cream", "ivory"],
        "analogous": ["orange", "rust", "terracotta", "olive", "brown"],
        "complementary": ["navy", "indigo", "plum", "maroon", "magenta", "teal"],
        "contrast": ["navy", "black", "maroon", "emerald", "indigo"],
        "neutral_accent": ["tan", "brown", "ivory", "gold", "white"],
    },
    "brown": {
        "monochrome": ["tan", "camel", "mocha", "espresso", "beige", "cream"],
        "analogous": ["rust", "terracotta", "mustard", "gold", "olive"],
        "complementary": ["teal", "navy", "sky blue", "ivory", "sage", "emerald"],
        "contrast": ["ivory", "white", "sky blue", "gold", "teal"],
        "neutral_accent": ["gold", "cream", "ivory", "tan", "black"],
    },
    "grey": {
        "monochrome": ["charcoal", "silver", "slate", "ash", "black", "white"],
        "analogous": ["navy", "lavender", "dusty blue", "mauve"],
        "complementary": ["blush", "burgundy", "mustard", "emerald", "coral", "camel"],
        "contrast": ["black", "white", "burgundy", "cobalt", "red"],
        "neutral_accent": ["silver", "white", "black", "blush", "navy"],
    },
    "purple": {
        "monochrome": ["lavender", "lilac", "plum", "mauve", "violet"],
        "analogous": ["navy", "rose", "burgundy", "magenta", "silver"],
        "complementary": ["gold", "mustard", "sage", "olive", "champagne", "ivory"],
        "contrast": ["ivory", "gold", "silver", "champagne", "white"],
        "neutral_accent": ["silver", "gold", "ivory", "grey", "black"],
    },
}

# Canonical color family aliases for normalization
COLOR_FAMILY_ALIASES: Dict[str, str] = {
    "beige": "beige", "cream": "beige", "sand": "beige", "khaki": "beige", "taupe": "beige",
    "oatmeal": "beige", "camel": "beige", "ecru": "beige", "nude": "beige", "champagne": "beige",
    "white": "white", "ivory": "white", "off-white": "white", "off white": "white", "pearl": "white",
    "black": "black", "jet black": "black", "onyx": "black", "noir": "black",
    "navy": "navy", "navy blue": "navy", "midnight blue": "navy", "indigo": "navy",
    "blue": "blue", "sky blue": "blue", "cobalt": "blue", "denim": "blue", "teal": "blue", "aqua": "blue",
    "maroon": "maroon", "burgundy": "maroon", "wine": "maroon", "oxblood": "maroon", "crimson": "red",
    "red": "red", "scarlet": "red", "coral": "red", "rust": "brown", "terracotta": "brown",
    "green": "green", "olive": "green", "sage": "green", "emerald": "green", "mint": "green", "pistachio": "green", "forest": "green",
    "pink": "pink", "blush": "pink", "rose": "pink", "dusty rose": "pink", "magenta": "pink", "fuchsia": "pink", "peach": "pink", "mauve": "pink",
    "yellow": "yellow", "mustard": "yellow", "gold": "yellow", "golden": "yellow", "ochre": "yellow", "amber": "yellow", "marigold": "yellow",
    "brown": "brown", "mocha": "brown", "chocolate": "brown", "espresso": "brown", "tan": "brown", "cognac": "brown", "bronze": "brown",
    "grey": "grey", "gray": "grey", "charcoal": "grey", "silver": "grey", "slate": "grey",
    "purple": "purple", "lavender": "purple", "lilac": "purple", "violet": "purple", "plum": "purple",
}

# Curated knowledge chunks keyed by topic for selective retrieval
FASHION_KNOWLEDGE_CHUNKS: Dict[str, str] = {
    "color_theory": (
        "COLOUR THEORY & HARMONY: Balance visual weight across value (light/dark), chroma (muted/vibrant), "
        "and temperature (warm/cool). Neutral bases like beige, ivory, black, navy, and grey support tonal "
        "(monochrome), warm-metallic (gold/antique gold/tan), or jewel-tone contrast accents (maroon, emerald, "
        "navy, plum). Keep at most one hero accent colour when the primary garment already features embroidery or prints."
    ),
    "indian_styling": (
        "INDIAN & FESTIVE STYLING: Pair kurtas, anarkalis, and ethnic sets with complementary dupattas "
        "(organza, chiffon, chanderi, or silk-blend appearance) and artisanal footwear (embroidered juttis, "
        "kolhapuris, mojaris, or low block-heel sandals). For embroidered neutral/beige kurtas, gold/antique-gold, "
        "maroon, emerald, blush, or tonal ivory dupattas and metallic or embroidered juttis create an elevated cultural look."
    ),
    "western_styling": (
        "WESTERN & CONTEMPORARY STYLING: Pair structured tops/blazers with clean-line trousers or midi skirts; "
        "pair dresses with proportionate footwear (minimal block heels, loafers, ballet flats, or clean sneakers "
        "for casual) and structured bags. Maintain visual continuity across metal hardware (gold vs silver) and leather tones."
    ),
    "fusion_styling": (
        "INDO-WESTERN FUSION: Blend ethnic pieces (kurtas, embroidered jackets) with tailored wide-leg trousers, "
        "palazzos, or straight denim, anchored by oxidized silver or muted gold accessories and comfortable flats/mules."
    ),
    "silhouettes_proportions": (
        "SILHOUETTES & PROPORTIONS (NON-DOGMATIC): Balance volume visually—pair relaxed/flowy tops or kurtas "
        "with straight, tapered, or fluid palazzos depending on the wearer's preferred drape; pair structured "
        "bottoms with softer tops. Neckline & face-shape harmony are gentle suggestions (e.g. V-necks and elongated "
        "earrings add verticality; rounded collars and studs soften angles), never rigid rules."
    ),
    "fabrics_textures": (
        "FABRICS & TEXTURES: Contrast textures thoughtfully (matte cotton/linen with subtle metallic leather, "
        "sheer organza/chiffon dupatta over matte embroidered kurta, structured leather bag with fluid knits). "
        "Visual fabric cues from photos are appearances only (e.g. 'cotton-like weave', 'sheer organza-like'); "
        "never claim exact fiber composition percentages without label data."
    ),
    "occasion_combinations": (
        "OCCASION COMBINATIONS: "
        "• College / Cultural Event: Breathable, photogenic, all-day comfortable footwear (juttis, flats, low block heels), "
        "lightweight statement dupatta/earrings, budget-conscious versatility. "
        "• Wedding / Festive: Elevated sheen, zari/mirror/pearl accents, dressy potli/clutch, metallic heels or bridal juttis. "
        "• Work / Office: Clean silhouettes, muted/tonal palette, closed-toe loafers or low pumps, structured tote. "
        "• Casual / Weekend: Effortless sneakers/sandals, minimal crossbody, relaxed layering. "
        "• Evening / Party: Higher contrast or metallic accents, sleek clutch, dressy footwear."
    ),
    "footwear_pairing": (
        "FOOTWEAR PAIRING: Match formality and comfort constraints first. When user avoids high heels or prioritizes "
        "walking comfort, prioritize embroidered juttis, kolhapuris, loafers, ballet flats, mules, or low block heels (<2 in). "
        "Match shoe tone to either the garment's secondary embroidery/accent color, bag hardware, or a skin-adjacent neutral (tan/beige/gold)."
    ),
    "accessory_pairing": (
        "ACCESSORY & DUPATTA PAIRING: If the base garment has rich embroidery near the neckline, prefer statement earrings "
        "(jhumkas, chandbalis, pearls) over heavy necklaces, and choose a dupatta with refined borders so embroidery does not clash. "
        "For minimalist solid garments, layered necklaces, textured scarves/stoles, or structured bags add focal interest."
    ),
    "user_preference_rules": (
        "USER PREFERENCE & OVERRIDE PRECEDENCE: Explicit user constraints (budget cap, avoided colours/styles, "
        "comfort rules such as 'no high heels', selected occasion/style) ALWAYS override general profile defaults "
        "and general fashion conventions. Treat body/face/skin-tone profile insights as supportive suggestions."
    ),
}


def normalize_color_family(color_text: Optional[str]) -> str:
    """Map any color phrase to a canonical family in COLOR_HARMONY_MAP."""
    if not color_text:
        return "beige"
    lower = color_text.strip().lower()
    if lower in COLOR_FAMILY_ALIASES:
        return COLOR_FAMILY_ALIASES[lower]
    for alias, family in COLOR_FAMILY_ALIASES.items():
        if alias in lower:
            return family
    return "beige"


def get_harmonious_colors(
    base_color: Optional[str],
    harmony_preference: str = "balanced",
) -> Tuple[List[str], str]:
    """Return (harmonious_color_names, resolved_rule) for a base garment color."""
    family = normalize_color_family(base_color)
    rules = COLOR_HARMONY_MAP.get(family, COLOR_HARMONY_MAP["beige"])
    pref = (harmony_preference or "balanced").strip().lower()

    if pref in rules:
        return list(rules[pref]), pref

    # Balanced default merges neutral_accent + complementary + top monochrome tones
    merged: List[str] = []
    for key in ("neutral_accent", "complementary", "analogous", "monochrome"):
        for c in rules.get(key, []):
            if c not in merged:
                merged.append(c)
    return merged[:12], "balanced"


def retrieve_relevant_knowledge(
    *,
    garment_category: Optional[str] = None,
    cultural_context: Optional[str] = None,
    target_categories: Optional[List[str]] = None,
    occasion: Optional[str] = None,
    has_profile: bool = False,
    max_chunks: int = 5,
) -> Tuple[List[str], str]:
    """
    Selectively retrieve only the fashion knowledge base topics relevant to the
    current garment + user request, keeping prompt token usage lean.
    Returns (topic_names, formatted_knowledge_block).
    """
    selected_topics: List[str] = ["color_theory", "user_preference_rules"]

    ctx = (cultural_context or "").lower()
    g_cat = (garment_category or "").lower()
    targets = [t.lower() for t in (target_categories or [])]

    if ctx == "indian" or any(
        k in g_cat or any(k in t for t in targets)
        for k in ("kurta", "kurti", "saree", "lehenga", "dupatta", "ethnic", "jutti", "anarkali", "salwar")
    ):
        selected_topics.append("indian_styling")
    elif ctx == "fusion":
        selected_topics.append("fusion_styling")
    else:
        selected_topics.append("western_styling")

    if occasion:
        selected_topics.append("occasion_combinations")

    if any(t in ("footwear", "shoes", "juttis", "sandals", "heels", "flats", "sneakers") for t in targets):
        selected_topics.append("footwear_pairing")

    if any(t in ("accessories", "dupatta", "scarf", "stole", "jewellery", "jewelry", "bags", "bag") for t in targets):
        selected_topics.append("accessory_pairing")

    if has_profile:
        selected_topics.append("silhouettes_proportions")

    if len(selected_topics) < max_chunks:
        selected_topics.append("fabrics_textures")

    # Deduplicate while preserving priority order and cap to max_chunks
    deduped: List[str] = []
    for topic in selected_topics:
        if topic in FASHION_KNOWLEDGE_CHUNKS and topic not in deduped:
            deduped.append(topic)
        if len(deduped) >= max_chunks:
            break

    block = "\n".join(f"- {FASHION_KNOWLEDGE_CHUNKS[t]}" for t in deduped)
    return deduped, block
