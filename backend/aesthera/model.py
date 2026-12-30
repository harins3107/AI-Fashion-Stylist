"""
AESTHÉRA Multi-Task Fashion Adapter v2 Architecture.

Upgraded residual + contrastive MLP trained on Marqo-FashionSigLIP 768-d embeddings using
5,000+ stratified real images from the Kaggle Fashion Product Images Small dataset:
- Head 1 (`category_head`): 17 fine-grained Indian + Western classes (separating `blouse_top`,
  `tshirt`, `shirt`, `sweater_knit`, `outerwear`, `kurta`, `saree`, `dupatta`, `kurta_set`,
  `dress`, `trousers`, `jeans`, `skirt`, `casual_shoes`, `heels_flats`, `bag`, `accessories`)
- Head 2 (`pattern_head`): 4 supervised pattern classes (`solid`, `striped`, `checked`, `printed_floral`)
  eliminating zero-shot pattern hallucinations on minimalist solid garments
- Head 3 (`gender_head`): 3 classes (`women`, `men`, `unisex`)
- Head 4 (`usage_head`): 4 classes (`ethnic`, `casual`, `formal`, `sports`)
- Head 5 (`indian_wear_head`): Binary Indian ethnic vs Western/Universal probability
- Head 6 (`style_proj`): 256-d L2-normalized contrastive style embedding trained with
  Supervised Contrastive Loss so sleek formal tops cluster tightly away from noisy casual prints
"""

from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

AESTHERA_CATEGORIES: List[str] = [
    "blouse_top",
    "tshirt",
    "shirt",
    "sweater_knit",
    "outerwear",
    "kurta",
    "saree",
    "dupatta",
    "kurta_set",
    "dress",
    "trousers",
    "jeans",
    "skirt",
    "casual_shoes",
    "heels_flats",
    "bag",
    "jewellery",
    "accessories",
]

INDIAN_ETHNIC_CATEGORIES = frozenset({"kurta", "saree", "dupatta", "kurta_set"})
TOP_FAMILY_CATEGORIES = frozenset({"blouse_top", "tshirt", "shirt", "sweater_knit", "outerwear"})
BOTTOM_FAMILY_CATEGORIES = frozenset({"trousers", "jeans", "skirt"})
FOOTWEAR_FAMILY_CATEGORIES = frozenset({"casual_shoes", "heels_flats"})
ACCESSORY_FAMILY_CATEGORIES = frozenset({"bag", "jewellery", "accessories", "dupatta"})

AESTHERA_PATTERNS: List[str] = ["solid", "striped", "checked", "printed_floral"]

AESTHERA_GENDERS: List[str] = ["women", "men", "unisex"]

AESTHERA_USAGES: List[str] = ["ethnic", "casual", "formal", "sports"]

# Map raw Kaggle articleType -> AESTHÉRA v3 unified fine-grained label
KAGGLE_ARTICLE_TO_CATEGORY: Dict[str, str] = {
    "Tops": "blouse_top",
    "Tunics": "blouse_top",
    "Tshirts": "tshirt",
    "Shirts": "shirt",
    "Sweaters": "sweater_knit",
    "Sweatshirts": "sweater_knit",
    "Jackets": "outerwear",
    "Blazers": "outerwear",
    "Waistcoat": "outerwear",
    "Shrug": "outerwear",
    "Nehru Jackets": "outerwear",
    "Kurtas": "kurta",
    "Kurtis": "kurta",
    "Sarees": "saree",
    "Dupatta": "dupatta",
    "Stoles": "dupatta",
    "Kurta Sets": "kurta_set",
    "Salwar and Dupatta": "kurta_set",
    "Salwar": "kurta_set",
    "Churidar": "kurta_set",
    "Patiala": "kurta_set",
    "Lehenga Choli": "kurta_set",
    "Dresses": "dress",
    "Trousers": "trousers",
    "Jeans": "jeans",
    "Skirts": "skirt",
    "Casual Shoes": "casual_shoes",
    "Sports Shoes": "casual_shoes",
    "Heels": "heels_flats",
    "Flats": "heels_flats",
    "Sandals": "heels_flats",
    "Handbags": "bag",
    "Clutches": "bag",
    "Backpacks": "bag",
    "Laptop Bag": "bag",
    "Earrings": "jewellery",
    "Necklace and Chains": "jewellery",
    "Pendant": "jewellery",
    "Ring": "jewellery",
    "Bangle": "jewellery",
    "Bracelet": "jewellery",
    "Jewellery Set": "jewellery",
    "Belts": "accessories",
    "Watches": "accessories",
}

CATEGORY_DISPLAY_PROMPTS: Dict[str, str] = {
    "blouse_top": "a women's stylish blouse or tailored top",
    "tshirt": "a casual t-shirt or tee",
    "shirt": "a collared button-down formal or casual shirt",
    "sweater_knit": "a knit sweater pullover or sweatshirt",
    "outerwear": "a blazer jacket waistcoat or structured coat",
    "kurta": "an Indian kurta or kurti tunic",
    "saree": "an Indian saree draped garment",
    "dupatta": "an Indian dupatta or embroidered scarf stole",
    "kurta_set": "an Indian kurta set salwar suit ethnic outfit",
    "dress": "a western dress or midi gown",
    "trousers": "tailored trousers or formal office pants",
    "jeans": "denim jeans pants",
    "skirt": "a skirt",
    "casual_shoes": "casual sneakers or sports shoes",
    "heels_flats": "heels flats loafers or dress sandals",
    "bag": "a handbag clutch or structured tote bag",
    "jewellery": "fashion earrings necklace bracelet or ethnic jewellery",
    "accessories": "a leather belt or wristwatch accessory",
}


class AESTHERAFashionAdapter(nn.Module):
    """Multi-task + contrastive residual adapter over Marqo-FashionSigLIP embeddings (v2)."""

    def __init__(
        self,
        embed_dim: int = 768,
        hidden_dim: int = 512,
        style_dim: int = 256,
        dropout: float = 0.25,
        num_categories: int = len(AESTHERA_CATEGORIES),
        num_patterns: int = len(AESTHERA_PATTERNS),
        num_genders: int = len(AESTHERA_GENDERS),
        num_usages: int = len(AESTHERA_USAGES),
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.style_dim = style_dim
        self.dropout = dropout

        self.input_norm = nn.LayerNorm(embed_dim)
        self.trunk = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.75),
        )
        self.residual_proj = nn.Linear(embed_dim, hidden_dim)
        self.trunk_norm = nn.LayerNorm(hidden_dim)

        self.category_head = nn.Linear(hidden_dim, num_categories)
        self.pattern_head = nn.Linear(hidden_dim, num_patterns)
        self.gender_head = nn.Linear(hidden_dim, num_genders)
        self.usage_head = nn.Linear(hidden_dim, num_usages)
        self.indian_wear_head = nn.Linear(hidden_dim, 1)

        # Contrastive style projection head (L2-normalized 256-d metric space)
        self.style_proj = nn.Sequential(
            nn.Linear(hidden_dim, style_dim),
            nn.GELU(),
            nn.Linear(style_dim, style_dim),
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        x_norm = self.input_norm(x)
        h = self.trunk_norm(self.trunk(x_norm) + self.residual_proj(x_norm))
        style_embed = F.normalize(self.style_proj(h), p=2, dim=-1)
        return {
            "category_logits": self.category_head(h),
            "pattern_logits": self.pattern_head(h),
            "gender_logits": self.gender_head(h),
            "usage_logits": self.usage_head(h),
            "indian_wear_logit": self.indian_wear_head(h).squeeze(-1),
            "style_embed": style_embed,
            "adapted_embed": h,
        }
