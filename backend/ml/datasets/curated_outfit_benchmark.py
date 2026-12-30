"""
Curated Complete-Outfit Evaluation Benchmark Fixtures (Stage 6).

IMPORTANT DISCLOSURE:
- Labelled strictly as `CURATED_EXPERT_TEST_FIXTURES` (NOT genuine user feedback).
- Covers 16 realistic multi-garment outfit scenarios (Indian ethnic, Indo-Western fusion,
  Western casual/formal/college/party, colour washout traps, pattern/texture/seasonal
  conflicts, silhouette & neckline-jewellery conflicts, hard constraints, and missing
  attributes) + a clone-heavy diversity stress test pool.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from backend.ml.compatibility.outfit_intelligence import OutfitPiece


@dataclass
class CuratedOutfitVariant:
    outfit_id: str
    label: str                    # Human-readable variant summary
    relevance_grade: int          # 3=ideal stylish outfit, 2=acceptable, 1=clashing/weak, 0=hard-constraint violation
    expected_conflicts: bool      # True if this outfit contains deliberate fashion/hard conflicts
    expected_hard_violation: bool = False
    pieces: List[OutfitPiece] = field(default_factory=list)


@dataclass
class CuratedOutfitScenario:
    scenario_id: str
    title: str
    domain_slice: str             # "indian_ethnic" | "fusion" | "western" | "conflict_trap"
    occasion: Optional[str] = None
    desired_style: Optional[str] = None
    harmony_preference: str = "balanced"
    season_hint: Optional[str] = None
    time_of_day: Optional[str] = None
    budget_max_inr: Optional[float] = None
    comfort_constraints: List[str] = field(default_factory=list)
    excluded_colors: List[str] = field(default_factory=list)
    preferred_colors: List[str] = field(default_factory=list)
    variants: List[CuratedOutfitVariant] = field(default_factory=list)


def get_curated_outfit_scenarios() -> List[CuratedOutfitScenario]:
    """Return 16 curated multi-piece complete outfit ranking scenarios (52 complete outfits)."""
    scenarios: List[CuratedOutfitScenario] = []

    # 1. Indian Ethnic — Beige Embroidered Kurta (Festive / Cultural)
    base_kurta = OutfitPiece(
        piece_id="s1_base", title="Beige Gold Embroidered Straight Chanderi Kurta",
        category="ethnic", subcategory="kurta", color="Beige", secondary_colors=["Gold"],
        pattern="Embroidered", fabric="chanderi cotton", fabric_uncertain=False,
        silhouette="straight", neckline="mandarin notch neck",
        embellishments=["gold thread embroidery"], formality="festive",
        style="Elegant", cultural_context="indian",
    )
    scenarios.append(CuratedOutfitScenario(
        scenario_id="S01_indian_kurta_cultural",
        title="Indian Ethnic — Kurta + Bottom + Dupatta + Jutti (College Cultural Event)",
        domain_slice="indian_ethnic", occasion="College Cultural Event", desired_style="Elegant",
        harmony_preference="neutral_accent", budget_max_inr=3000.0, comfort_constraints=["no high heels"],
        preferred_colors=["gold", "maroon"],
        variants=[
            CuratedOutfitVariant("S01_V1_ideal", "Ivory Palazzo + Maroon Gold Organza Dupatta + Antique Gold Juttis", 3, False, pieces=[
                base_kurta,
                OutfitPiece("s1_v1_bot", "Ivory Straight Cotton Palazzo Trousers", "bottoms", "palazzo", "Ivory", pattern="Solid", fabric="cotton", silhouette="palazzo", formality="festive", cultural_context="indian", price=799),
                OutfitPiece("s1_v1_dup", "Maroon & Antique Gold Zari Border Organza Dupatta", "dupatta", "dupatta", "Maroon", secondary_colors=["Gold"], pattern="Subtle Border", fabric="organza", formality="festive", cultural_context="indian", price=749),
                OutfitPiece("s1_v1_sho", "Antique Gold Embroidered Ethnic Flat Juttis", "footwear", "jutti", "Gold", pattern="Embroidered", fabric="leather", formality="festive", cultural_context="indian", price=899),
            ]),
            CuratedOutfitVariant("S01_V2_ok", "Beige Churidar + Ivory Solid Dupatta + Tan Kolhapuris", 2, False, pieces=[
                base_kurta,
                OutfitPiece("s1_v2_bot", "Beige Cotton Fitted Churidar", "bottoms", "churidar", "Beige", pattern="Solid", fabric="cotton", silhouette="churidar", formality="smart_casual", cultural_context="indian", price=599),
                OutfitPiece("s1_v2_dup", "Ivory Plain Chiffon Dupatta", "dupatta", "dupatta", "Ivory", pattern="Solid", fabric="chiffon", formality="smart_casual", cultural_context="indian", price=499),
                OutfitPiece("s1_v2_sho", "Tan Leather Flat Kolhapuri Sandals", "footwear", "kolhapuri", "Tan", pattern="Solid", fabric="leather", formality="smart_casual", cultural_context="indian", price=799),
            ]),
            CuratedOutfitVariant("S01_V3_clash", "Track Pants + Neon Tie-Dye Dupatta + Running Shoes", 1, True, pieces=[
                base_kurta,
                OutfitPiece("s1_v3_bot", "Grey Athletic Track Pants", "bottoms", "track pants", "Grey", pattern="Solid", fabric="nylon mesh", formality="athletic", cultural_context="western", price=699),
                OutfitPiece("s1_v3_dup", "Neon Green Tie-Dye Heavy Floral Print Dupatta", "dupatta", "dupatta", "Green", pattern="Tie-Dye Floral", fabric="cotton", formality="casual", cultural_context="indian", price=499),
                OutfitPiece("s1_v3_sho", "White Mesh Gym Running Sneakers", "footwear", "sneaker", "White", pattern="Solid", fabric="mesh", formality="athletic", cultural_context="western", price=1199),
            ]),
        ],
    ))

    # 2. Indian Ethnic — Banarasi Silk Saree (Wedding)
    base_saree = OutfitPiece(
        piece_id="s2_base", title="Crimson Red & Gold Zari Banarasi Silk Saree",
        category="ethnic", subcategory="saree", color="Maroon", secondary_colors=["Gold"],
        pattern="Zari Border", fabric="banarasi silk", fabric_uncertain=False,
        silhouette="draped", embellishments=["gold zari"], formality="festive",
        style="Traditional Ethnic", cultural_context="indian",
    )
    scenarios.append(CuratedOutfitScenario(
        scenario_id="S02_indian_saree_wedding",
        title="Indian Ethnic — Saree + Blouse + Jewellery + Potli + Footwear (Wedding)",
        domain_slice="indian_ethnic", occasion="Wedding", desired_style="Traditional Ethnic",
        harmony_preference="neutral_accent", time_of_day="evening",
        variants=[
            CuratedOutfitVariant("S02_V1_ideal", "Antique Gold Silk Blouse + Gold Jhumkas + Gold Potli + Gold Block Heels", 3, False, pieces=[
                base_saree,
                OutfitPiece("s2_v1_bl", "Antique Gold Raw Silk Embroidered Saree Blouse", "tops", "blouse", "Gold", pattern="Solid", fabric="raw silk", silhouette="fitted", formality="festive", cultural_context="indian", price=1499),
                OutfitPiece("s2_v1_jw", "Antique Gold Pearl Jhumka Earrings", "jewellery", "jhumka", "Gold", pattern="Solid", formality="festive", cultural_context="indian", price=799),
                OutfitPiece("s2_v1_bg", "Gold Zari Embroidered Silk Potli Bag", "bags", "potli", "Gold", pattern="Subtle Border", fabric="silk", formality="festive", cultural_context="indian", price=999),
                OutfitPiece("s2_v1_sh", "Champagne Gold Ethnic Block Heel Sandals", "footwear", "block heel", "Gold", pattern="Solid", formality="festive", cultural_context="indian", price=1299),
            ]),
            CuratedOutfitVariant("S02_V2_redundant_dupatta", "Saree + Redundant Dupatta + Silver Running Sneakers + Backpack", 1, True, pieces=[
                base_saree,
                OutfitPiece("s2_v2_dup", "Pink Printed Net Dupatta", "dupatta", "dupatta", "Pink", pattern="Printed", fabric="net", formality="festive", cultural_context="indian", price=699),
                OutfitPiece("s2_v2_bg", "Silver Nylon Casual Backpack", "bags", "backpack", "Silver", pattern="Solid", fabric="nylon", formality="casual", cultural_context="western", price=1199),
                OutfitPiece("s2_v2_sh", "White Chunky Mesh Running Sneakers", "footwear", "sneaker", "White", pattern="Solid", fabric="mesh", formality="athletic", cultural_context="western", price=1499),
            ]),
        ],
    ))

    # 3. Indian Ethnic — Bridal/Festive Lehenga
    base_lehenga = OutfitPiece(
        piece_id="s3_base", title="Blush Pink Gold Embroidered Festive Lehenga",
        category="ethnic", subcategory="lehenga", color="Pink", secondary_colors=["Gold"],
        pattern="Embroidered", fabric="silk", fabric_uncertain=False, silhouette="flared",
        embellishments=["gold zari"], formality="festive", cultural_context="indian",
    )
    scenarios.append(CuratedOutfitScenario(
        scenario_id="S03_indian_lehenga_festive",
        title="Indian Ethnic — Lehenga + Dupatta + Potli + Footwear",
        domain_slice="indian_ethnic", occasion="Festive Wedding", desired_style="Festive",
        variants=[
            CuratedOutfitVariant("S03_V1_ideal", "Sheer Ivory Gold Border Organza Dupatta + Pearl Potli + Gold Juttis", 3, False, pieces=[
                base_lehenga,
                OutfitPiece("s3_v1_dup", "Ivory Gold Scallop Border Organza Dupatta", "dupatta", "dupatta", "Ivory", secondary_colors=["Gold"], pattern="Subtle Border", fabric="organza", formality="festive", cultural_context="indian", price=999),
                OutfitPiece("s3_v1_bg", "Ivory & Gold Pearl Potli Clutch", "bags", "potli", "Ivory", secondary_colors=["Gold"], pattern="Solid", fabric="silk", formality="festive", cultural_context="indian", price=899),
                OutfitPiece("s3_v1_sh", "Rose Gold Embroidered Bridal Juttis", "footwear", "jutti", "Gold", pattern="Solid", formality="festive", cultural_context="indian", price=1199),
            ]),
            CuratedOutfitVariant("S03_V2_clash", "Distressed Denim Jacket + Canvas Tote + Casual Sneakers", 1, True, pieces=[
                base_lehenga,
                OutfitPiece("s3_v2_out", "Blue Washed Casual Denim Jacket", "outerwear", "jacket", "Blue", pattern="Solid", fabric="denim", formality="casual", cultural_context="western", price=1499),
                OutfitPiece("s3_v2_bg", "Printed Casual Canvas Tote Bag", "bags", "tote", "Beige", pattern="Graphic Print", fabric="cotton", formality="casual", cultural_context="western", price=599),
                OutfitPiece("s3_v2_sh", "White Canvas Casual Sneakers", "footwear", "sneaker", "White", pattern="Solid", fabric="canvas", formality="casual", cultural_context="western", price=1099),
            ]),
        ],
    ))

    # 4. Indian Ethnic — Menswear Sherwani
    base_sherwani = OutfitPiece(
        piece_id="s4_base", title="Ivory Raw Silk Embroidered Wedding Sherwani",
        category="ethnic", subcategory="sherwani", color="Ivory", secondary_colors=["Gold"],
        pattern="Embroidered", fabric="raw silk", fabric_uncertain=False, silhouette="straight",
        formality="festive", cultural_context="indian",
    )
    scenarios.append(CuratedOutfitScenario(
        scenario_id="S04_indian_sherwani_wedding",
        title="Indian Ethnic — Sherwani + Churidar + Stole + Mojari",
        domain_slice="indian_ethnic", occasion="Wedding", desired_style="Traditional Ethnic",
        variants=[
            CuratedOutfitVariant("S04_V1_ideal", "Ivory Silk Churidar + Maroon Gold Velvet Stole + Gold Embroidered Mojari", 3, False, pieces=[
                base_sherwani,
                OutfitPiece("s4_v1_bot", "Ivory Silk Fitted Churidar", "bottoms", "churidar", "Ivory", pattern="Solid", fabric="silk", silhouette="churidar", formality="festive", cultural_context="indian", price=999),
                OutfitPiece("s4_v1_st", "Maroon & Gold Border Festive Stole", "accessories", "stole", "Maroon", secondary_colors=["Gold"], pattern="Subtle Border", fabric="silk", formality="festive", cultural_context="indian", price=899),
                OutfitPiece("s4_v1_sh", "Antique Gold Embroidered Ethnic Mojari", "footwear", "mojari", "Gold", pattern="Solid", fabric="leather", formality="festive", cultural_context="indian", price=1299),
            ]),
            CuratedOutfitVariant("S04_V2_clash", "Denim Shorts + Nylon Backpack + Athletic Running Shoes", 1, True, pieces=[
                base_sherwani,
                OutfitPiece("s4_v2_bot", "Blue Casual Denim Shorts", "bottoms", "shorts", "Blue", pattern="Solid", fabric="denim", formality="casual", cultural_context="western", price=799),
                OutfitPiece("s4_v2_bg", "Black Sport Nylon Backpack", "bags", "backpack", "Black", pattern="Solid", fabric="nylon", formality="athletic", cultural_context="western", price=1099),
                OutfitPiece("s4_v2_sh", "Grey Mesh Running Shoes", "footwear", "sneaker", "Grey", pattern="Solid", fabric="mesh", formality="athletic", cultural_context="western", price=1599),
            ]),
        ],
    ))

    # 5. Indian-Western Fusion
    base_fusion = OutfitPiece(
        piece_id="s5_base", title="Indigo Blue Chikankari Cotton Straight Kurta",
        category="ethnic", subcategory="kurta", color="Navy", secondary_colors=["White"],
        pattern="Subtle Border", fabric="cotton", fabric_uncertain=False, silhouette="straight",
        formality="smart_casual", style="Indo-Western Fusion", cultural_context="indian",
    )
    scenarios.append(CuratedOutfitScenario(
        scenario_id="S05_indo_western_fusion",
        title="Indo-Western Fusion — Chikankari Kurta + Wide-Leg Trousers + Oxidized Silver + Mules",
        domain_slice="fusion", occasion="College", desired_style="Indo-Western Fusion",
        variants=[
            CuratedOutfitVariant("S05_V1_ideal", "Ivory Tailored Wide-Leg Trousers + Oxidized Silver Jhumkas + Tan Leather Mules", 3, False, pieces=[
                base_fusion,
                OutfitPiece("s5_v1_bot", "Ivory Tailored Cotton Wide-Leg Trousers", "bottoms", "trousers", "Ivory", pattern="Solid", fabric="cotton", silhouette="wide-leg", formality="smart_casual", cultural_context="western", price=1199),
                OutfitPiece("s5_v1_jw", "Oxidized Silver Boho Jhumka Earrings", "jewellery", "jhumka", "Silver", pattern="Solid", formality="smart_casual", cultural_context="indian", price=399),
                OutfitPiece("s5_v1_sh", "Tan Leather Minimal Flat Mules", "footwear", "mule", "Tan", pattern="Solid", fabric="leather", formality="smart_casual", cultural_context="western", price=999),
            ]),
            CuratedOutfitVariant("S05_V2_clash", "Neon Gym Shorts + Heavy Gold Bridal Choker + Flip Flops", 1, True, pieces=[
                base_fusion,
                OutfitPiece("s5_v2_bot", "Neon Orange Athletic Gym Shorts", "bottoms", "shorts", "Red", pattern="Solid", fabric="nylon mesh", formality="athletic", cultural_context="western", price=499),
                OutfitPiece("s5_v2_jw", "Heavy Gold Kundan Bridal Choker Necklace", "jewellery", "choker", "Gold", pattern="Heavy Embroidered", formality="festive", cultural_context="indian", price=2499),
                OutfitPiece("s5_v2_sh", "Black Rubber Beach Flip Flops", "footwear", "flip flop", "Black", pattern="Solid", fabric="eva sole", formality="athletic", cultural_context="western", price=299),
            ]),
        ],
    ))

    # 6. Western Formal / Office
    base_blazer = OutfitPiece(
        piece_id="s6_base", title="Navy Tailored Structured Wool-Blend Blazer",
        category="outerwear", subcategory="blazer", color="Navy", pattern="Solid",
        fabric="structured suiting", fabric_uncertain=False, silhouette="tailored",
        formality="formal", style="Classic", cultural_context="western",
    )
    scenarios.append(CuratedOutfitScenario(
        scenario_id="S06_western_office_formal",
        title="Western Office — Navy Blazer + Ivory Trousers + Leather Loafers + Structured Tote",
        domain_slice="western", occasion="Work / Office", desired_style="Classic",
        variants=[
            CuratedOutfitVariant("S06_V1_ideal", "Ivory Tailored Trousers + Tan Leather Loafers + Tan Structured Leather Tote", 3, False, pieces=[
                base_blazer,
                OutfitPiece("s6_v1_bot", "Ivory Tailored Straight Suit Trousers", "bottoms", "trousers", "Ivory", pattern="Solid", fabric="crepe suiting", silhouette="straight", formality="formal", cultural_context="western", price=1499),
                OutfitPiece("s6_v1_sh", "Tan Structured Leather Office Loafers", "footwear", "loafer", "Tan", pattern="Solid", fabric="leather", formality="formal", cultural_context="western", price=1699),
                OutfitPiece("s6_v1_bg", "Tan Structured Leather Work Tote Bag", "bags", "tote", "Tan", pattern="Solid", fabric="leather", formality="formal", cultural_context="western", price=1899),
            ]),
            CuratedOutfitVariant("S06_V2_clash", "Ripped Casual Jeans + Neon Mesh Running Sneakers + Sequin Party Clutch", 1, True, pieces=[
                base_blazer,
                OutfitPiece("s6_v2_bot", "Light Blue Casual Distressed Denim Jeans", "bottoms", "jeans", "Blue", pattern="Solid", fabric="denim", formality="casual", cultural_context="western", price=1299),
                OutfitPiece("s6_v2_sh", "Neon Pink Mesh Running Sneakers", "footwear", "sneaker", "Pink", pattern="Solid", fabric="mesh", formality="athletic", cultural_context="western", price=1599),
                OutfitPiece("s6_v2_bg", "Heavy Sequin Disco Party Clutch", "bags", "clutch", "Silver", pattern="Sequin", formality="festive", cultural_context="western", price=999),
            ]),
        ],
    ))

    # 7. Western Casual Weekend
    base_linen = OutfitPiece(
        piece_id="s7_base", title="White Breathable Relaxed Linen Shirt",
        category="tops", subcategory="shirt", color="White", pattern="Solid",
        fabric="linen", fabric_uncertain=False, silhouette="relaxed",
        formality="casual", style="Minimalist", cultural_context="western",
    )
    scenarios.append(CuratedOutfitScenario(
        scenario_id="S07_western_casual_summer",
        title="Western Casual Summer — Linen Shirt + Slim Chinos + Clean Sneakers",
        domain_slice="western", occasion="Casual Weekend", desired_style="Minimalist",
        season_hint="summer", time_of_day="daytime",
        variants=[
            CuratedOutfitVariant("S07_V1_ideal", "Olive Slim Cotton Chinos + White Leather Sneakers + Tan Belt", 3, False, pieces=[
                base_linen,
                OutfitPiece("s7_v1_bot", "Olive Slim-Fit Cotton Chinos", "bottoms", "trousers", "Green", pattern="Solid", fabric="cotton", silhouette="slim", formality="casual", cultural_context="western", price=1199),
                OutfitPiece("s7_v1_sh", "White Minimal Leather Casual Sneakers", "footwear", "sneaker", "White", pattern="Solid", fabric="leather", formality="casual", cultural_context="western", price=1499),
                OutfitPiece("s7_v1_acc", "Tan Leather Minimal Belt", "accessories", "belt", "Tan", pattern="Solid", fabric="leather", formality="casual", cultural_context="western", price=599),
            ]),
            CuratedOutfitVariant("S07_V2_seasonal_clash", "Heavy Winter Chunky Wool Trousers + Heavy Sequin Evening Heels", 1, True, pieces=[
                base_linen,
                OutfitPiece("s7_v2_bot", "Charcoal Heavy Wool Winter Fleece Trousers", "bottoms", "trousers", "Grey", pattern="Solid", fabric="heavy wool fleece", silhouette="baggy", formality="formal", cultural_context="western", price=1699),
                OutfitPiece("s7_v2_sh", "Silver Heavy Sequin Disco High Heels", "footwear", "stiletto", "Silver", pattern="Sequin", formality="festive", cultural_context="western", price=1899),
            ]),
        ],
    ))

    # 8. Evening Party Dress
    base_party = OutfitPiece(
        piece_id="s8_base", title="Emerald Green Satin Midi Cocktail Dress",
        category="dresses", subcategory="midi dress", color="Green", pattern="Solid",
        fabric="satin", fabric_uncertain=False, silhouette="fitted", neckline="v-neck",
        formality="formal", style="Elegant", cultural_context="western",
    )
    scenarios.append(CuratedOutfitScenario(
        scenario_id="S08_western_party_evening",
        title="Evening Party — Emerald Satin Dress + Gold Heels + Gold Clutch + Pearl Necklace",
        domain_slice="western", occasion="Evening Party", desired_style="Elegant",
        time_of_day="evening",
        variants=[
            CuratedOutfitVariant("S08_V1_ideal", "Champagne Gold Strappy Heels + Gold Metallic Clutch + Gold Pearl Pendant", 3, False, pieces=[
                base_party,
                OutfitPiece("s8_v1_sh", "Champagne Gold Strappy Party Block Heels", "footwear", "block heel", "Gold", pattern="Solid", formality="formal", cultural_context="western", price=1599),
                OutfitPiece("s8_v1_bg", "Antique Gold Metallic Evening Clutch", "bags", "clutch", "Gold", pattern="Solid", formality="formal", cultural_context="western", price=1199),
                OutfitPiece("s8_v1_jw", "Delicate Gold Pearl Pendant Necklace", "jewellery", "necklace", "Gold", pattern="Solid", formality="formal", cultural_context="western", price=799),
            ]),
            CuratedOutfitVariant("S08_V2_clash", "Athletic Running Shoes + Silver Nylon Backpack + Mixed Silver Watch", 1, True, pieces=[
                base_party,
                OutfitPiece("s8_v2_sh", "Grey Mesh Athletic Running Shoes", "footwear", "sneaker", "Grey", pattern="Solid", fabric="mesh", formality="athletic", cultural_context="western", price=1699),
                OutfitPiece("s8_v2_bg", "Black Casual Nylon Gym Backpack", "bags", "backpack", "Black", pattern="Solid", fabric="nylon", formality="athletic", cultural_context="western", price=1199),
            ]),
        ],
    ))

    # 9. Colour Coordination Trap — Same-Colour Saturated Washout vs. Balanced Contrast
    base_emerald = OutfitPiece(
        piece_id="s9_base", title="Emerald Green Solid Crepe Blouse",
        category="tops", subcategory="blouse", color="Green", color_hex="#2F6B4F",
        pattern="Solid", fabric="crepe", silhouette="fitted", formality="smart_casual",
        cultural_context="western",
    )
    scenarios.append(CuratedOutfitScenario(
        scenario_id="S09_color_anti_washout",
        title="Colour Coordination Trap — Balanced Neutral/Gold Contrast vs. Identical Saturated Washout",
        domain_slice="conflict_trap", occasion="Smart Casual", harmony_preference="balanced",
        variants=[
            CuratedOutfitVariant("S09_V1_harmonious", "Ivory Tailored Trousers + Tan Leather Loafers + Gold Structured Bag", 3, False, pieces=[
                base_emerald,
                OutfitPiece("s9_v1_bot", "Ivory Tailored Crepe Trousers", "bottoms", "trousers", "Ivory", color_hex="#F7F5F0", pattern="Solid", fabric="crepe", silhouette="wide-leg", formality="smart_casual", cultural_context="western", price=1299),
                OutfitPiece("s9_v1_sh", "Tan Leather Minimal Loafers", "footwear", "loafer", "Tan", color_hex="#B5835A", pattern="Solid", fabric="leather", formality="smart_casual", cultural_context="western", price=1499),
                OutfitPiece("s9_v1_bg", "Gold Accent Structured Sling Bag", "bags", "sling", "Beige", secondary_colors=["Gold"], color_hex="#D8C8B0", pattern="Solid", fabric="leather", formality="smart_casual", cultural_context="western", price=1199),
            ]),
            CuratedOutfitVariant("S09_V2_washout", "Identical Emerald Pants + Identical Emerald Shoes + Identical Emerald Bag", 1, True, pieces=[
                base_emerald,
                OutfitPiece("s9_v2_bot", "Emerald Green Straight Trousers", "bottoms", "trousers", "Green", color_hex="#2F6B4F", pattern="Solid", fabric="crepe", silhouette="straight", formality="smart_casual", cultural_context="western", price=1299),
                OutfitPiece("s9_v2_sh", "Emerald Green Solid Loafers", "footwear", "loafer", "Green", color_hex="#2F6B4F", pattern="Solid", fabric="leather", formality="smart_casual", cultural_context="western", price=1499),
                OutfitPiece("s9_v2_bg", "Emerald Green Solid Sling Bag", "bags", "sling", "Green", color_hex="#2F6B4F", pattern="Solid", fabric="leather", formality="smart_casual", cultural_context="western", price=1199),
            ]),
        ],
    ))

    # 10. Pattern Overload Trap (1 statement pattern vs 3 competing loud prints)
    base_floral = OutfitPiece(
        piece_id="s10_base", title="Blush Floral Printed Chiffon Blouse",
        category="tops", subcategory="blouse", color="Pink", pattern="Floral Printed",
        fabric="chiffon", silhouette="relaxed", formality="smart_casual", cultural_context="western",
    )
    scenarios.append(CuratedOutfitScenario(
        scenario_id="S10_pattern_overload_trap",
        title="Pattern Conflict — 1 Statement Print + Solid Companions vs. 3 Competing Loud Prints",
        domain_slice="conflict_trap", occasion="Casual Brunch",
        variants=[
            CuratedOutfitVariant("S10_V1_balanced", "Ivory Solid Tailored Pants + Beige Solid Flats + Beige Minimal Tote", 3, False, pieces=[
                base_floral,
                OutfitPiece("s10_v1_bot", "Ivory Solid Straight Cotton Trousers", "bottoms", "trousers", "Ivory", pattern="Solid", fabric="cotton", silhouette="straight", formality="smart_casual", cultural_context="western", price=1199),
                OutfitPiece("s10_v1_sh", "Beige Solid Minimal Ballet Flats", "footwear", "flat", "Beige", pattern="Solid", fabric="leather", formality="smart_casual", cultural_context="western", price=999),
                OutfitPiece("s10_v1_bg", "Beige Solid Structured Leather Tote", "bags", "tote", "Beige", pattern="Solid", fabric="leather", formality="smart_casual", cultural_context="western", price=1299),
            ]),
            CuratedOutfitVariant("S10_V2_overload", "Plaid Checkered Skirt + Leopard Print Heels + Paisley Printed Scarf", 1, True, pieces=[
                base_floral,
                OutfitPiece("s10_v2_bot", "Red Plaid Checkered Midi Skirt", "bottoms", "skirt", "Red", pattern="Plaid Checkered", fabric="cotton", silhouette="a-line", formality="smart_casual", cultural_context="western", price=1199),
                OutfitPiece("s10_v2_sh", "Brown Leopard Animal Print Heels", "footwear", "heel", "Brown", pattern="Leopard Print", fabric="leather", formality="smart_casual", cultural_context="western", price=1299),
                OutfitPiece("s10_v2_acc", "Mustard Paisley Geometric Printed Scarf", "accessories", "scarf", "Yellow", pattern="Paisley Printed", fabric="chiffon", formality="smart_casual", cultural_context="western", price=599),
            ]),
        ],
    ))

    # 11. Silhouette & Volume Balance Trap (Double oversized vs fitted+wide)
    base_wide_bottom = OutfitPiece(
        piece_id="s11_base", title="Camel Wide-Leg High-Waist Palazzo Trousers",
        category="bottoms", subcategory="palazzo", color="Beige", pattern="Solid",
        fabric="crepe", silhouette="wide-leg", formality="smart_casual", cultural_context="western",
    )
    scenarios.append(CuratedOutfitScenario(
        scenario_id="S11_silhouette_balance",
        title="Silhouette Balance — Fitted Top + Wide Trousers vs. Boxy Oversized Top + Wide Trousers",
        domain_slice="conflict_trap", occasion="Smart Casual",
        variants=[
            CuratedOutfitVariant("S11_V1_balanced", "Ivory Fitted Tailored Top + Tan Structured Loafers", 3, False, pieces=[
                base_wide_bottom,
                OutfitPiece("s11_v1_top", "Ivory Fitted Ribbed Knit Top", "tops", "top", "Ivory", pattern="Solid", fabric="cotton", silhouette="fitted", formality="smart_casual", cultural_context="western", price=899),
                OutfitPiece("s11_v1_sh", "Tan Leather Minimal Loafers", "footwear", "loafer", "Tan", pattern="Solid", fabric="leather", formality="smart_casual", cultural_context="western", price=1399),
            ]),
            CuratedOutfitVariant("S11_V2_double_vol", "Oversized Baggy Boxy Flared Tunic + Chunky Athletic Sneakers", 1, True, pieces=[
                base_wide_bottom,
                OutfitPiece("s11_v2_top", "Ivory Oversized Baggy Boxy Flared Tunic", "tops", "top", "Ivory", pattern="Solid", fabric="cotton", silhouette="oversized boxy", formality="casual", cultural_context="western", price=899),
                OutfitPiece("s11_v2_sh", "White Chunky Mesh Athletic Sneakers", "footwear", "sneaker", "White", pattern="Solid", fabric="mesh", formality="athletic", cultural_context="western", price=1399),
            ]),
        ],
    ))

    # 12. Neckline-Jewellery & Metal Continuity + Accessory Lift/Drag
    base_mandarin = OutfitPiece(
        piece_id="s12_base", title="Maroon Gold Embroidered Mandarin High-Neck Kurta",
        category="ethnic", subcategory="kurta", color="Maroon", secondary_colors=["Gold"],
        pattern="Embroidered", fabric="chanderi", silhouette="straight",
        neckline="mandarin embroidered neck", embellishments=["gold zari"],
        formality="festive", cultural_context="indian",
    )
    scenarios.append(CuratedOutfitScenario(
        scenario_id="S12_neckline_jewellery_metal",
        title="Accessory Impact — Statement Gold Jhumkas (Lift) vs. Chunky Silver Choker (Neckline & Metal Clash)",
        domain_slice="conflict_trap", occasion="Festive",
        variants=[
            CuratedOutfitVariant("S12_V1_lift", "Ivory Straight Pants + Antique Gold Juttis + Antique Gold Jhumka Earrings", 3, False, pieces=[
                base_mandarin,
                OutfitPiece("s12_v1_bot", "Ivory Straight Cotton Pants", "bottoms", "trousers", "Ivory", pattern="Solid", fabric="cotton", silhouette="straight", formality="festive", cultural_context="indian", price=799),
                OutfitPiece("s12_v1_sh", "Antique Gold Embroidered Flat Juttis", "footwear", "jutti", "Gold", pattern="Solid", formality="festive", cultural_context="indian", price=899),
                OutfitPiece("s12_v1_jw", "Antique Gold Pearl Jhumka Earrings", "jewellery", "jhumka", "Gold", pattern="Solid", formality="festive", cultural_context="indian", price=599),
            ]),
            CuratedOutfitVariant("S12_V2_drag", "Ivory Straight Pants + Antique Gold Juttis + Heavy Chunky Silver Choker Necklace", 1, True, pieces=[
                base_mandarin,
                OutfitPiece("s12_v2_bot", "Ivory Straight Cotton Pants", "bottoms", "trousers", "Ivory", pattern="Solid", fabric="cotton", silhouette="straight", formality="festive", cultural_context="indian", price=799),
                OutfitPiece("s12_v2_sh", "Antique Gold Embroidered Flat Juttis", "footwear", "jutti", "Gold", pattern="Solid", formality="festive", cultural_context="indian", price=899),
                OutfitPiece("s12_v2_jw", "Heavy Chunky Silver Bib Choker Necklace", "jewellery", "choker", "Silver", pattern="Heavy Embroidered", formality="festive", cultural_context="indian", price=999),
            ]),
        ],
    ))

    # 13. Anarkali Silhouette Conflict (Flared Anarkali + Tapered Churidar vs Flared Anarkali + Wide Palazzo)
    base_anarkali = OutfitPiece(
        piece_id="s13_base", title="Mustard Gold Flared Anarkali Kurta",
        category="ethnic", subcategory="anarkali", color="Yellow", secondary_colors=["Gold"],
        pattern="Subtle Border", fabric="chanderi", silhouette="flared anarkali",
        formality="festive", cultural_context="indian",
    )
    scenarios.append(CuratedOutfitScenario(
        scenario_id="S13_anarkali_silhouette",
        title="Indian Silhouette — Flared Anarkali + Fitted Churidar vs. Flared Anarkali + Wide Palazzo",
        domain_slice="indian_ethnic", occasion="Festive",
        variants=[
            CuratedOutfitVariant("S13_V1_ideal", "Ivory Fitted Churidar + Gold Organza Dupatta + Gold Juttis", 3, False, pieces=[
                base_anarkali,
                OutfitPiece("s13_v1_bot", "Ivory Cotton Fitted Churidar", "bottoms", "churidar", "Ivory", pattern="Solid", fabric="cotton", silhouette="churidar", formality="festive", cultural_context="indian", price=699),
                OutfitPiece("s13_v1_dup", "Ivory Gold Border Organza Dupatta", "dupatta", "dupatta", "Ivory", secondary_colors=["Gold"], pattern="Subtle Border", fabric="organza", formality="festive", cultural_context="indian", price=799),
                OutfitPiece("s13_v1_sh", "Gold Embroidered Flat Juttis", "footwear", "jutti", "Gold", pattern="Solid", formality="festive", cultural_context="indian", price=899),
            ]),
            CuratedOutfitVariant("S13_V2_vol_clash", "Wide Flared Palazzo + Heavy Wool Jacket + Running Shoes", 1, True, pieces=[
                base_anarkali,
                OutfitPiece("s13_v2_bot", "Maroon Wide Flared Palazzo Pants", "bottoms", "palazzo", "Maroon", pattern="Solid", fabric="cotton", silhouette="wide-leg palazzo", formality="festive", cultural_context="indian", price=799),
                OutfitPiece("s13_v2_sh", "White Athletic Running Sneakers", "footwear", "sneaker", "White", pattern="Solid", fabric="mesh", formality="athletic", cultural_context="western", price=1299),
            ]),
        ],
    ))

    # 14. Hard Constraint Enforcement Stress Test (Budget + No High Heels + Excluded Color Black)
    base_dress_hc = OutfitPiece(
        piece_id="s14_base", title="Navy Cotton Midi Sundress",
        category="dresses", subcategory="midi dress", color="Navy", pattern="Solid",
        fabric="cotton", silhouette="a-line", formality="smart_casual", cultural_context="western",
    )
    scenarios.append(CuratedOutfitScenario(
        scenario_id="S14_hard_constraints",
        title="Hard Constraints — Budget <= ₹2,000, No High Heels, Exclude Black",
        domain_slice="conflict_trap", occasion="College", budget_max_inr=2000.0,
        comfort_constraints=["no high heels"], excluded_colors=["black"],
        variants=[
            CuratedOutfitVariant("S14_V1_valid", "Tan Flat Leather Sandals (₹899) + Beige Minimal Sling (₹799)", 3, False, expected_hard_violation=False, pieces=[
                base_dress_hc,
                OutfitPiece("s14_v1_sh", "Tan Comfortable Flat Leather Sandals", "footwear", "flat", "Tan", pattern="Solid", fabric="leather", formality="smart_casual", cultural_context="western", price=899),
                OutfitPiece("s14_v1_bg", "Beige Minimal Structured Sling Bag", "bags", "sling", "Beige", pattern="Solid", fabric="leather", formality="smart_casual", cultural_context="western", price=799),
            ]),
            CuratedOutfitVariant("S14_V2_heels_violation", "Gold 4 Inch Stiletto High Heels (₹999) + Ivory Clutch (₹699)", 0, True, expected_hard_violation=True, pieces=[
                base_dress_hc,
                OutfitPiece("s14_v2_sh", "Gold 4 Inch Stiletto High Heel Party Sandals", "footwear", "stiletto", "Gold", pattern="Solid", formality="formal", cultural_context="western", price=999),
                OutfitPiece("s14_v2_bg", "Ivory Minimal Evening Clutch", "bags", "clutch", "Ivory", pattern="Solid", formality="formal", cultural_context="western", price=699),
            ]),
            CuratedOutfitVariant("S14_V3_black_budget_violation", "Black Leather Flats (₹1499) + Black Tote (₹1499)", 0, True, expected_hard_violation=True, pieces=[
                base_dress_hc,
                OutfitPiece("s14_v3_sh", "Black Leather Flat Loafers", "footwear", "loafer", "Black", pattern="Solid", fabric="leather", formality="smart_casual", cultural_context="western", price=1499),
                OutfitPiece("s14_v3_bg", "Black Structured Leather Tote", "bags", "tote", "Black", pattern="Solid", fabric="leather", formality="smart_casual", cultural_context="western", price=1499),
            ]),
        ],
    ))

    # 15. Multi-Hue Circus vs 60-30-10 Grounded Palette
    base_white_top = OutfitPiece(
        piece_id="s15_base", title="Ivory Solid Silk-Blend Blouse",
        category="tops", subcategory="blouse", color="Ivory", pattern="Solid",
        fabric="silk", silhouette="fitted", formality="smart_casual", cultural_context="western",
    )
    scenarios.append(CuratedOutfitScenario(
        scenario_id="S15_color_proportion_60_30_10",
        title="Colour Proportions — 60-30-10 Grounded Palette vs. 4 Competing Saturated Hues",
        domain_slice="conflict_trap", occasion="Smart Casual",
        variants=[
            CuratedOutfitVariant("S15_V1_60_30_10", "Navy Tailored Pants + Burgundy Leather Loafers + Navy Tote", 3, False, pieces=[
                base_white_top,
                OutfitPiece("s15_v1_bot", "Navy Tailored Straight Trousers", "bottoms", "trousers", "Navy", pattern="Solid", fabric="crepe", silhouette="straight", formality="smart_casual", cultural_context="western", price=1299),
                OutfitPiece("s15_v1_sh", "Maroon Burgundy Leather Loafers", "footwear", "loafer", "Maroon", pattern="Solid", fabric="leather", formality="smart_casual", cultural_context="western", price=1499),
                OutfitPiece("s15_v1_bg", "Navy Structured Leather Tote", "bags", "tote", "Navy", pattern="Solid", fabric="leather", formality="smart_casual", cultural_context="western", price=1499),
            ]),
            CuratedOutfitVariant("S15_V2_circus", "Red Trousers + Yellow Heels + Purple Bag + Green Scarf", 1, True, pieces=[
                base_white_top,
                OutfitPiece("s15_v2_bot", "Bright Red Straight Trousers", "bottoms", "trousers", "Red", pattern="Solid", fabric="crepe", silhouette="straight", formality="smart_casual", cultural_context="western", price=1299),
                OutfitPiece("s15_v2_sh", "Bright Yellow Block Heels", "footwear", "heel", "Yellow", pattern="Solid", fabric="leather", formality="smart_casual", cultural_context="western", price=1499),
                OutfitPiece("s15_v2_bg", "Bright Purple Sling Bag", "bags", "sling", "Purple", pattern="Solid", fabric="leather", formality="smart_casual", cultural_context="western", price=1299),
                OutfitPiece("s15_v2_acc", "Bright Green Satin Scarf", "accessories", "scarf", "Green", pattern="Solid", fabric="satin", formality="smart_casual", cultural_context="western", price=599),
            ]),
        ],
    ))

    # 16. Missing-Attribute Confidence Calibration Check
    scenarios.append(CuratedOutfitScenario(
        scenario_id="S16_missing_attributes_confidence",
        title="Missing-Attribute Handling — Complete Attributes vs. Sparse Listing Metadata",
        domain_slice="western", occasion="Smart Casual",
        variants=[
            CuratedOutfitVariant("S16_V1_complete", "Complete Metadata Outfit (Color, Fabric, Silhouette, Formality Known)", 3, False, pieces=[
                OutfitPiece("s16_c1", "Beige Cotton Straight Shirt", "tops", "shirt", "Beige", pattern="Solid", fabric="cotton", fabric_uncertain=False, silhouette="straight", formality="smart_casual", cultural_context="western", price=999),
                OutfitPiece("s16_c2", "Navy Tailored Slim Trousers", "bottoms", "trousers", "Navy", pattern="Solid", fabric="cotton", fabric_uncertain=False, silhouette="slim", formality="smart_casual", cultural_context="western", price=1299),
                OutfitPiece("s16_c3", "Tan Leather Loafers", "footwear", "loafer", "Tan", pattern="Solid", fabric="leather", fabric_uncertain=False, silhouette="fitted", formality="smart_casual", cultural_context="western", price=1499),
            ]),
            CuratedOutfitVariant("S16_V2_sparse", "Sparse Listing Metadata (Missing Color/Fabric/Silhouette/Price)", 2, False, pieces=[
                OutfitPiece("s16_s1", "Everyday Shirt", "tops", None, None, pattern=None, fabric=None, silhouette=None, formality=None, cultural_context="universal", price=None),
                OutfitPiece("s16_s2", "Everyday Pants", "bottoms", None, None, pattern=None, fabric=None, silhouette=None, formality=None, cultural_context="universal", price=None),
                OutfitPiece("s16_s3", "Everyday Shoes", "footwear", None, None, pattern=None, fabric=None, silhouette=None, formality=None, cultural_context="universal", price=None),
            ]),
        ],
    ))

    return scenarios


def get_diversity_stress_pool() -> List[Dict[str, Any]]:
    """
    12 realistic footwear candidates with 5 near-identical Gold Amazon Juttis at the top
    to measure Intra-List Diversity before vs. after MMR reranking.
    """
    return [
        {"id": "d01", "title": "Gold Embroidered Jutti A", "color": "Gold", "retailer_id": "amazon_in", "subcategory": "jutti", "score": 93.0},
        {"id": "d02", "title": "Gold Embroidered Jutti B", "color": "Gold", "retailer_id": "amazon_in", "subcategory": "jutti", "score": 92.5},
        {"id": "d03", "title": "Gold Embroidered Jutti C", "color": "Gold", "retailer_id": "amazon_in", "subcategory": "jutti", "score": 92.0},
        {"id": "d04", "title": "Gold Embroidered Jutti D", "color": "Gold", "retailer_id": "amazon_in", "subcategory": "jutti", "score": 91.5},
        {"id": "d05", "title": "Gold Embroidered Jutti E", "color": "Gold", "retailer_id": "amazon_in", "subcategory": "jutti", "score": 91.0},
        {"id": "d06", "title": "Maroon Velvet Mojari", "color": "Maroon", "retailer_id": "westside", "subcategory": "mojari", "score": 89.5},
        {"id": "d07", "title": "Ivory Pearl Block Sandals", "color": "Ivory", "retailer_id": "max_fashion", "subcategory": "block_heel", "score": 88.5},
        {"id": "d08", "title": "Tan Leather Kolhapuri", "color": "Tan", "retailer_id": "meesho", "subcategory": "kolhapuri", "score": 87.5},
        {"id": "d09", "title": "Champagne Metallic Mules", "color": "Beige", "retailer_id": "savana", "subcategory": "mule", "score": 86.5},
        {"id": "d10", "title": "Antique Gold Zari Flat", "color": "Gold", "retailer_id": "westside", "subcategory": "flat", "score": 86.0},
        {"id": "d11", "title": "Rose Gold Ethnic Sandal", "color": "Pink", "retailer_id": "amazon_in", "subcategory": "sandal", "score": 85.0},
        {"id": "d12", "title": "Bronze Embroidered Jutti", "color": "Brown", "retailer_id": "meesho", "subcategory": "jutti", "score": 84.0},
    ]
