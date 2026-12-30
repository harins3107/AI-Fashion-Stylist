"""
Stage 4 Deterministic Dataset Loaders:
1. Indian + Western Fashion Retrieval Diagnostics (`ashraq/fashion-product-images-small` shard 0)
   - STRICTLY diagnostic retrieval only (image-to-image, text-to-image).
   - NEVER used as outfit-compatibility labels.
2. Polyvore Wearable Outfits (`Marqo/polyvore` shard 0, Apache-2.0)
   - Filtered strictly to wearable fashion categories (excluding home decor/cosmetics).
   - Split strictly by `outfit_id` (60% train / 20% val / 20% test) with zero outfit/item leakage.
"""

from __future__ import annotations

import io
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import polars as pl
from PIL import Image

ASHRAQ_SHARD0 = Path(
    "backend/ml/datasets/cache/fashion_product_images_small/data/train-00000-of-00002-6cff4c59f91661c3.parquet"
)
POLYVORE_SHARD0 = Path(
    "backend/ml/datasets/cache/polyvore/data/data-00000-of-00006.parquet"
)

# Stratified diagnostic quotas (Total = 600: 200 Indian Ethnic + 400 Western/Accessories)
INDIAN_ETHNIC_QUOTAS: Dict[str, int] = {
    "Kurtas": 70,
    "Sarees": 50,
    "Kurtis": 35,
    "Dupatta": 25,
    "Kurta Sets": 20,
}

WESTERN_ACCESSORY_QUOTAS: Dict[str, int] = {
    "Shirts": 45,
    "Tops": 45,
    "Dresses": 45,
    "Jeans": 45,
    "Trousers": 45,
    "Casual Shoes": 40,
    "Heels": 40,
    "Flats": 35,
    "Handbags": 35,
    "Belts": 25,
}

# Map Polyvore granular categories -> coarse wearable fashion slots
# Non-wearable collage items (Home Decor, Cosmetics, Furniture, Beauty) are intentionally excluded.
POLYVORE_CATEGORY_MAP: Dict[str, str] = {
    # Tops
    "tops": "tops", "t-shirts": "tops", "tank tops": "tops", "blouses": "tops",
    "shirts": "tops", "sweaters": "tops", "tunics": "tops", "sweatshirts": "tops",
    "knitwear": "tops", "camisoles": "tops", "polo shirts": "tops", "hoodies": "tops",
    # Bottoms
    "jeans": "bottoms", "pants": "bottoms", "shorts": "bottoms", "skirts": "bottoms",
    "mini skirts": "bottoms", "midi skirts": "bottoms", "maxi skirts": "bottoms",
    "leggings": "bottoms", "trousers": "bottoms", "culottes": "bottoms",
    # Dresses
    "day dresses": "dresses", "cocktail dresses": "dresses", "dresses": "dresses",
    "gown": "dresses", "gowns": "dresses", "maxi dresses": "dresses",
    "jumpsuits": "dresses", "rompers": "dresses",
    # Outerwear
    "jackets": "outerwear", "coats": "outerwear", "blazers": "outerwear",
    "cardigans": "outerwear", "vests": "outerwear", "trench coats": "outerwear",
    "leather jackets": "outerwear", "denim jackets": "outerwear", "capes": "outerwear",
    # Footwear
    "pumps": "footwear", "ankle booties": "footwear", "boots": "footwear",
    "sandals": "footwear", "sneakers": "footwear", "flats": "footwear",
    "heels": "footwear", "loafers": "footwear", "wedges": "footwear",
    "oxfords": "footwear", "espadrilles": "footwear", "mules": "footwear",
    "shoes": "footwear", "platforms": "footwear",
    # Bags
    "handbags": "bags", "shoulder bags": "bags", "clutches": "bags",
    "tote bags": "bags", "crossbody bags": "bags", "backpacks": "bags",
    "satchels": "bags", "messenger bags": "bags", "bags": "bags", "wallets": "bags",
    # Accessories & Jewellery
    "necklaces": "jewellery", "earrings": "jewellery", "bracelets & bangles": "jewellery",
    "rings": "jewellery", "watches": "accessories", "sunglasses": "accessories",
    "hats": "accessories", "scarves": "accessories", "belts": "accessories",
    "gloves": "accessories", "hair accessories": "accessories",
}


@dataclass
class DiagnosticProductSample:
    item_id: int
    domain: str           # "indian_ethnic" | "western"
    article_type: str
    base_colour: str
    gender: str
    usage: str
    display_name: str
    text_query: str       # Clean descriptive query for text-to-image retrieval
    image_bytes: bytes

    def load_pil_rgb(self) -> Image.Image:
        return Image.open(io.BytesIO(self.image_bytes)).convert("RGB")


@dataclass
class PolyvoreItemSample:
    item_id: str
    outfit_id: str
    raw_category: str
    coarse_category: str
    text: str
    split: str            # "train" | "val" | "test"
    image_bytes: bytes

    def load_pil_rgb(self) -> Image.Image:
        return Image.open(io.BytesIO(self.image_bytes)).convert("RGB")


def load_indian_western_diagnostics(
    *,
    parquet_path: Path = ASHRAQ_SHARD0,
    seed: int = 42,
) -> Tuple[List[DiagnosticProductSample], Dict[str, object]]:
    """Load deterministic 600-item stratified Indian Ethnic + Western diagnostic set."""
    if not parquet_path.exists():
        raise FileNotFoundError(f"Diagnostic parquet not found: {parquet_path}")

    df = pl.read_parquet(parquet_path)
    rng = random.Random(seed)
    samples: List[DiagnosticProductSample] = []

    quotas_with_domain: List[Tuple[str, int, str]] = [
        (k, v, "indian_ethnic") for k, v in INDIAN_ETHNIC_QUOTAS.items()
    ] + [
        (k, v, "western") for k, v in WESTERN_ACCESSORY_QUOTAS.items()
    ]

    counts_by_type: Dict[str, int] = {}
    counts_by_domain: Dict[str, int] = {"indian_ethnic": 0, "western": 0}

    for art_type, quota, domain in quotas_with_domain:
        sub = df.filter(
            (pl.col("articleType") == art_type)
            & pl.col("baseColour").is_not_null()
            & pl.col("productDisplayName").is_not_null()
        )
        n_avail = sub.height
        idxs = list(range(n_avail))
        rng.shuffle(idxs)
        chosen = sorted(idxs[: min(quota, n_avail)])

        for i in chosen:
            r = sub.row(i, named=True)
            img_obj = r["image"]
            img_bytes = bytes(img_obj["bytes"]) if isinstance(img_obj, dict) else bytes(img_obj)
            color = str(r.get("baseColour") or "Neutral").strip()
            gender = str(r.get("gender") or "").strip()
            usage = str(r.get("usage") or "Casual").strip()
            disp = str(r.get("productDisplayName") or f"{color} {art_type}").strip()
            # Clean attribute-focused query (avoids leaking brand names while testing fashion semantics)
            q_parts = [color.lower(), art_type.lower()]
            if usage and usage.lower() not in ("na", "none"):
                q_parts.append(usage.lower())
            if gender and gender.lower() in ("men", "women"):
                q_parts.append(f"for {gender.lower()}")
            clean_query = " ".join(q_parts)

            samples.append(
                DiagnosticProductSample(
                    item_id=int(r["id"]),
                    domain=domain,
                    article_type=art_type,
                    base_colour=color,
                    gender=gender,
                    usage=usage,
                    display_name=disp,
                    text_query=clean_query,
                    image_bytes=img_bytes,
                )
            )
        counts_by_type[art_type] = len(chosen)
        counts_by_domain[domain] += len(chosen)

    stats = {
        "source_dataset": "ashraq/fashion-product-images-small (shard 0)",
        "usage_scope": "RETRIEVAL_DIAGNOSTICS_ONLY (not outfit compatibility labels)",
        "total_samples": len(samples),
        "counts_by_domain": counts_by_domain,
        "counts_by_article_type": counts_by_type,
        "seed": seed,
    }
    return samples, stats


def load_polyvore_wearable_outfits(
    *,
    parquet_path: Path = POLYVORE_SHARD0,
    max_outfits: int = 450,
    min_wearable_items: int = 3,
    seed: int = 42,
) -> Tuple[List[PolyvoreItemSample], Dict[str, object]]:
    """
    Load wearable Polyvore outfits grouped strictly by `outfit_id` and split 60/20/20
    (train/val/test) at the outfit level with zero outfit or item_ID leakage.
    """
    if not parquet_path.exists():
        raise FileNotFoundError(f"Polyvore parquet not found: {parquet_path}")

    df = pl.read_parquet(parquet_path)

    # Group wearable items by outfit_id
    outfits_map: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for row in df.iter_rows(named=True):
        raw_cat = str(row.get("category") or "").strip()
        coarse = POLYVORE_CATEGORY_MAP.get(raw_cat.lower())
        if coarse is None:
            continue
        item_id = str(row.get("item_ID") or "").strip()
        if "_" not in item_id:
            continue
        outfit_id = item_id.split("_", 1)[0]
        img_obj = row["image"]
        img_bytes = bytes(img_obj["bytes"]) if isinstance(img_obj, dict) else bytes(img_obj)
        outfits_map[outfit_id].append(
            {
                "item_id": item_id,
                "outfit_id": outfit_id,
                "raw_category": raw_cat,
                "coarse_category": coarse,
                "text": str(row.get("text") or raw_cat).strip(),
                "image_bytes": img_bytes,
            }
        )

    # Keep outfits with >= min_wearable_items AND >= 3 distinct coarse categories
    eligible_outfit_ids = sorted(
        oid
        for oid, items in outfits_map.items()
        if len(items) >= min_wearable_items
        and len({it["coarse_category"] for it in items}) >= 3
    )

    rng = random.Random(seed)
    rng.shuffle(eligible_outfit_ids)
    selected_oids = eligible_outfit_ids[: min(max_outfits, len(eligible_outfit_ids))]

    n_total = len(selected_oids)
    n_train = int(round(n_total * 0.60))
    n_val = int(round(n_total * 0.20))

    train_oids = set(selected_oids[:n_train])
    val_oids = set(selected_oids[n_train : n_train + n_val])
    test_oids = set(selected_oids[n_train + n_val :])

    assert train_oids.isdisjoint(val_oids)
    assert train_oids.isdisjoint(test_oids)
    assert val_oids.isdisjoint(test_oids)

    items: List[PolyvoreItemSample] = []
    split_item_counts = {"train": 0, "val": 0, "test": 0}
    coarse_counts: Dict[str, int] = defaultdict(int)

    for oid in selected_oids:
        split = "train" if oid in train_oids else ("val" if oid in val_oids else "test")
        for it in outfits_map[oid]:
            items.append(
                PolyvoreItemSample(
                    item_id=str(it["item_id"]),
                    outfit_id=oid,
                    raw_category=str(it["raw_category"]),
                    coarse_category=str(it["coarse_category"]),
                    text=str(it["text"]),
                    split=split,
                    image_bytes=bytes(it["image_bytes"]),
                )
            )
            split_item_counts[split] += 1
            coarse_counts[str(it["coarse_category"])] += 1

    stats = {
        "source_dataset": "Marqo/polyvore (shard 0, Apache-2.0 card; xthan/polyvore-dataset)",
        "total_eligible_wearable_outfits_in_shard": len(eligible_outfit_ids),
        "selected_outfits": n_total,
        "outfits_by_split": {"train": len(train_oids), "val": len(val_oids), "test": len(test_oids)},
        "items_by_split": split_item_counts,
        "total_items": len(items),
        "items_by_coarse_category": dict(sorted(coarse_counts.items())),
        "seed": seed,
        "strict_outfit_disjoint_splits": True,
    }
    return items, stats
