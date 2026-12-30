"""
Fashionpedia Validation Split Loader & Canonical 7-Class Taxonomy Mapping.

Loads ONLY the verified CC BY 4.0 validation parquet shard from
`detection-datasets/fashionpedia` (1,158 images, 80.92 MiB) without downloading
the 3.2 GiB training split.
"""

from __future__ import annotations

import io
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import polars as pl
from PIL import Image

FASHIONPEDIA_VAL_PARQUET = Path(
    "backend/ml/datasets/cache/fashionpedia/data/val-00000-of-00001-0b29e85429788213.parquet"
)

# Exact 46 Fashionpedia category names (verified from dataset_infos.json)
FASHIONPEDIA_46_LABELS: List[str] = [
    "shirt, blouse",
    "top, t-shirt, sweatshirt",
    "sweater",
    "cardigan",
    "jacket",
    "vest",
    "pants",
    "shorts",
    "skirt",
    "coat",
    "dress",
    "jumpsuit",
    "cape",
    "glasses",
    "hat",
    "headband, head covering, hair accessory",
    "tie",
    "glove",
    "watch",
    "belt",
    "leg warmer",
    "tights, stockings",
    "sock",
    "shoe",
    "bag, wallet",
    "scarf",
    "umbrella",
    "hood",
    "collar",
    "lapel",
    "epaulette",
    "sleeve",
    "pocket",
    "neckline",
    "buckle",
    "zipper",
    "applique",
    "bead",
    "bow",
    "flower",
    "fringe",
    "ribbon",
    "rivet",
    "ruffle",
    "sequin",
    "tassel",
]

# Exact 7 canonical garment classes for apples-to-apples comparison
CANONICAL_7_CLASSES: List[str] = [
    "top",
    "bottom",
    "dress",
    "outer",
    "shoes",
    "bag",
    "hat",
]

# Explicit mapping from Fashionpedia 46 category IDs -> Canonical 7 garment class names.
# Sub-parts (collar, sleeve, pocket, etc.) and unmapped accessories (glasses, tie, belt, scarf)
# intentionally map to None so both models are judged strictly on shared garment categories.
FASHIONPEDIA_ID_TO_CANONICAL_7: Dict[int, Optional[str]] = {
    0: "top",      # shirt, blouse
    1: "top",      # top, t-shirt, sweatshirt
    2: "top",      # sweater
    3: "outer",    # cardigan
    4: "outer",    # jacket
    5: "outer",    # vest
    6: "bottom",   # pants
    7: "bottom",   # shorts
    8: "bottom",   # skirt
    9: "outer",    # coat
    10: "dress",   # dress
    11: "dress",   # jumpsuit
    12: "outer",   # cape
    14: "hat",     # hat
    23: "shoes",   # shoe
    24: "bag",     # bag, wallet
}

# Exact mapping for yainage90/fashion-object-detection label names -> Canonical 7
YAINAGE90_LABEL_TO_CANONICAL_7: Dict[str, str] = {
    "top": "top",
    "bottom": "bottom",
    "dress": "dress",
    "outer": "outer",
    "shoes": "shoes",
    "bag": "bag",
    "hat": "hat",
}


@dataclass
class DetectionSample:
    image_id: int
    width: int
    height: int
    image_bytes: bytes
    gt_boxes_46: List[List[float]]       # [x1, y1, x2, y2] in pixel coords
    gt_labels_46: List[int]              # Fashionpedia 0..45
    gt_boxes_7: List[List[float]]        # [x1, y1, x2, y2] mapped to canonical 7
    gt_labels_7: List[str]               # Canonical 7 class names

    def load_pil_rgb(self) -> Image.Image:
        return Image.open(io.BytesIO(self.image_bytes)).convert("RGB")


def load_fashionpedia_val_samples(
    *,
    parquet_path: Path = FASHIONPEDIA_VAL_PARQUET,
    max_samples: int = 300,
    seed: int = 42,
) -> Tuple[List[DetectionSample], Dict[str, int]]:
    """
    Load Fashionpedia validation split deterministically.
    Returns (samples, dataset_stats).
    """
    if not parquet_path.exists():
        raise FileNotFoundError(
            f"Fashionpedia validation parquet not found at {parquet_path}."
        )

    df = pl.read_parquet(parquet_path)
    total_rows = len(df)

    indices = list(range(total_rows))
    if max_samples and 0 < max_samples < total_rows:
        rng = random.Random(seed)
        rng.shuffle(indices)
        indices = sorted(indices[:max_samples])

    samples: List[DetectionSample] = []
    gt7_counts: Dict[str, int] = {c: 0 for c in CANONICAL_7_CLASSES}
    total_gt46 = 0

    for idx in indices:
        row = df.row(idx, named=True)
        objs = row["objects"]
        raw_boxes = objs["bbox"]
        raw_cats = objs["category"]

        boxes_46: List[List[float]] = []
        labels_46: List[int] = []
        boxes_7: List[List[float]] = []
        labels_7: List[str] = []

        for box, cat_id in zip(raw_boxes, raw_cats):
            x1, y1, x2, y2 = [float(c) for c in box]
            if x2 <= x1 or y2 <= y1:
                continue
            cid = int(cat_id)
            boxes_46.append([x1, y1, x2, y2])
            labels_46.append(cid)
            total_gt46 += 1

            mapped = FASHIONPEDIA_ID_TO_CANONICAL_7.get(cid)
            if mapped is not None:
                boxes_7.append([x1, y1, x2, y2])
                labels_7.append(mapped)
                gt7_counts[mapped] += 1

        samples.append(
            DetectionSample(
                image_id=int(row["image_id"]),
                width=int(row["width"]),
                height=int(row["height"]),
                image_bytes=bytes(row["image"]["bytes"]),
                gt_boxes_46=boxes_46,
                gt_labels_46=labels_46,
                gt_boxes_7=boxes_7,
                gt_labels_7=labels_7,
            )
        )

    stats = {
        "total_val_split_images": total_rows,
        "evaluated_images": len(samples),
        "total_gt_boxes_46": total_gt46,
        "total_gt_boxes_canonical_7": sum(gt7_counts.values()),
        "gt_counts_canonical_7": gt7_counts,
    }
    return samples, stats
