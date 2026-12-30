"""
Stage 9 — Real Shopping Product Acquisition & Pre-Improvement Diagnostic Snapshot.

Fetches genuine live product listings via the existing HybridShoppingRouter
(SerpApi Google Shopping India + OpenWeb Ninja Amazon India) across all five
Stage 9 outfit combination families:
  1. Tops and bottoms
  2. Dresses and outerwear
  3. Sarees, blouses and accessories
  4. Kurtas, trousers, palazzos and dupattas
  5. Footwear, handbags and jewellery

Never creates fictional products or product URLs. Persists the genuine fetched
listings to `backend/ml/evaluation/reports/stage9_real_products_snapshot.json`
so before-vs-after compatibility evaluations compare the EXACT same real catalog
without repeating live API credit spend.
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from backend.core.config import load_env
from backend.shopping.models import ShoppingFilter
from backend.shopping.providers.factory import get_active_provider

REAL_QUERIES: List[Dict[str, Any]] = [
    # 1. Tops & Bottoms
    {"key": "bottoms_tailored_trousers", "target_category": "bottoms", "query": "beige tailored trousers women", "max_price": 3000},
    {"key": "footwear_white_sneakers", "target_category": "footwear", "query": "white casual sneakers women", "max_price": 3000},
    # 2. Dresses & Outerwear
    {"key": "outerwear_blazer", "target_category": "outerwear", "query": "structured blazer jacket women", "max_price": 3500},
    {"key": "footwear_block_heels", "target_category": "footwear", "query": "nude gold block heel sandals women", "max_price": 3000},
    # 3. Sarees, Blouses & Accessories
    {"key": "tops_saree_blouse", "target_category": "tops", "query": "gold silk saree blouse readymade", "max_price": 2500},
    {"key": "jewellery_kundan_jhumka", "target_category": "jewellery", "query": "gold kundan jhumka earrings women", "max_price": 2000},
    # 4. Kurtas, Trousers, Palazzos & Dupattas
    {"key": "bottoms_ivory_palazzo", "target_category": "bottoms", "query": "ivory white cotton palazzo trousers women", "max_price": 2000},
    {"key": "dupatta_gold_silk", "target_category": "dupatta", "query": "ivory gold silk organza dupatta", "max_price": 2000},
    # 5. Footwear, Handbags & Jewellery (Ethnic + Fusion + Western)
    {"key": "footwear_ethnic_jutti", "target_category": "footwear", "query": "gold embroidered jutti flats women", "max_price": 2000},
    {"key": "bags_potli_clutch", "target_category": "bags", "query": "gold embroidered potli clutch bag women", "max_price": 2000},
    {"key": "jewellery_oxidized_silver", "target_category": "jewellery", "query": "oxidized silver jhumka earrings women", "max_price": 1500},
    {"key": "bags_structured_sling", "target_category": "bags", "query": "tan beige structured sling clutch bag women", "max_price": 2500},
    {"key": "tops_ivory_shirt", "target_category": "tops", "query": "ivory white cotton shirt top women", "max_price": 2000},
]


async def _fetch_all() -> Dict[str, Any]:
    load_env()
    provider = get_active_provider()
    out: Dict[str, Any] = {
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "provider_id": provider.provider_id,
        "provider_name": provider.provider_name,
        "is_live": provider.is_live,
        "queries": {},
        "total_real_products": 0,
        "retailer_counts": {},
    }

    retailer_counts: Dict[str, int] = {}
    total = 0

    for spec in REAL_QUERIES:
        flt = ShoppingFilter(
            query=spec["query"],
            category=spec["target_category"] if spec["target_category"] in ("tops", "bottoms", "dresses", "footwear", "bags", "jewellery", "accessories") else "all",
            max_price=spec["max_price"],
            limit=12,
        )
        res = await provider.asearch_with_metadata(flt)
        items = [c.to_dict() for c in res.candidates]
        for it in items:
            rid = str(it.get("retailer") or it.get("retailer_id") or "unknown")
            retailer_counts[rid] = retailer_counts.get(rid, 0) + 1
        total += len(items)
        out["queries"][spec["key"]] = {
            "query": spec["query"],
            "target_category": spec["target_category"],
            "max_price": spec["max_price"],
            "count": len(items),
            "retailer_statuses": [rs.to_dict() for rs in res.retailer_statuses],
            "error": res.error,
            "products": items,
        }
        print(f"  [{spec['key']}] query='{spec['query']}' -> {len(items)} real products (err={res.error})")

    out["total_real_products"] = total
    out["retailer_counts"] = retailer_counts
    return out


def main() -> None:
    snapshot = asyncio.run(_fetch_all())
    out_path = Path("backend/ml/evaluation/reports/stage9_real_products_snapshot.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
    print(
        f"\nSaved {snapshot['total_real_products']} real products from {snapshot['provider_name']} "
        f"across {len(snapshot['retailer_counts'])} retailers -> {out_path}"
    )
    print("Retailer breakdown:", json.dumps(snapshot["retailer_counts"]))


if __name__ == "__main__":
    main()
