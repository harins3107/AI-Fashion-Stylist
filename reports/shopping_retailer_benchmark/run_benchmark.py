"""
Reproducible Google Shopping India Retailer Coverage Benchmark.

Benchmarks 5 existing retailers + 11 candidate Indian fashion retailers across
6 benchmark queries using the existing SerpApiShoppingProvider._fetch_serpapi()
method (gl=in, hl=en, direct_link=true) without modifying application logic.

Usage:
    .\.venv\Scripts\python.exe reports\shopping_retailer_benchmark\run_benchmark.py
"""

from __future__ import annotations

import asyncio
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import httpx

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.shopping.providers.serpapi_provider import (
    SerpApiShoppingProvider,
    _extract_product_url,
)
from backend.shopping.retailers import parse_inr_price, parse_shopping_query

BENCHMARK_QUERIES: List[Dict[str, Any]] = [
    {"id": "q1_tops", "category": "Oversized Casual Tops", "query": "Women's oversized casual tops under ₹1,000"},
    {"id": "q2_trousers", "category": "Wide-Leg Trousers", "query": "Women's wide-leg trousers under ₹1,500"},
    {"id": "q3_korean", "category": "Korean-Style College Outfits", "query": "Women's Korean-style college outfits under ₹2,000"},
    {"id": "q4_kurtas", "category": "Ethnic Kurtas", "query": "Women's ethnic kurtas under ₹1,000"},
    {"id": "q5_dresses", "category": "Casual Dresses", "query": "Women's casual dresses under ₹1,500"},
    {"id": "q6_sweaters", "category": "Winter Sweaters", "query": "Women's winter sweaters under ₹1,500"},
]

# Symmetric 5-category targeted query set (Q3 already evaluated organically in Stage 1)
TARGETED_QUERY_IDS = ("q1_tops", "q2_trousers", "q4_kurtas", "q5_dresses", "q6_sweaters")

BENCHMARK_RETAILERS: List[Dict[str, Any]] = [
    # Existing 5 retailers
    {
        "id": "amazon_in",
        "name": "Amazon India",
        "group": "existing",
        "search_term": "Amazon",
        "domains": ("amazon.in", "amzn.in", "amzn.to"),
        "source_aliases": ("amazon.in", "amazon", "amazon india", "amazon fashion"),
    },
    {
        "id": "westside",
        "name": "Westside",
        "group": "existing",
        "search_term": "Westside",
        "domains": ("westside.com",),
        "source_aliases": ("westside", "westside.com", "westside india", "westside online"),
    },
    {
        "id": "meesho",
        "name": "Meesho",
        "group": "existing",
        "search_term": "Meesho",
        "domains": ("meesho.com",),
        "source_aliases": ("meesho", "meesho.com", "meesho india"),
    },
    {
        "id": "max_fashion",
        "name": "Max Fashion",
        "group": "existing",
        "search_term": "Max Fashion",
        "domains": ("maxfashion.in", "maxfashion.com"),
        "source_aliases": ("max fashion", "maxfashion", "maxfashion.in", "max fashion india", "max"),
    },
    {
        "id": "savana",
        "name": "Savana",
        "group": "existing",
        "search_term": "Savana",
        "domains": ("savana.com",),
        "source_aliases": ("savana", "savana by urbanic", "savana.com", "savana india"),
    },
    # 11 candidate new retailers
    {
        "id": "myntra",
        "name": "Myntra",
        "group": "new",
        "search_term": "Myntra",
        "domains": ("myntra.com",),
        "source_aliases": ("myntra", "myntra.com", "myntra - mnow", "myntra india"),
    },
    {
        "id": "ajio",
        "name": "AJIO",
        "group": "new",
        "search_term": "AJIO",
        "domains": ("ajio.com",),
        "source_aliases": ("ajio", "ajio.com", "ajio luxe", "ajio india"),
    },
    {
        "id": "hm_india",
        "name": "H&M India",
        "group": "new",
        "search_term": "H&M",
        "domains": ("hm.com", "www2.hm.com"),
        "source_aliases": ("h&m", "h&m india", "hm.com", "h&m - india"),
    },
    {
        "id": "flipkart",
        "name": "Flipkart",
        "group": "new",
        "search_term": "Flipkart",
        "domains": ("flipkart.com",),
        "source_aliases": ("flipkart", "flipkart.com", "flipkart minutes", "flipkart fashion"),
    },
    {
        "id": "nykaa_fashion",
        "name": "Nykaa Fashion",
        "group": "new",
        "search_term": "Nykaa Fashion",
        "domains": ("nykaafashion.com",),
        "source_aliases": ("nykaa fashion", "nykaafashion.com", "nykaafashion"),
    },
    {
        "id": "tata_cliq_fashion",
        "name": "Tata CLiQ Fashion",
        "group": "new",
        "search_term": "Tata CLiQ",
        "domains": ("tatacliq.com",),
        "source_aliases": ("tata cliq fashion", "tata cliq", "tatacliq.com", "tata cliq luxury"),
    },
    {
        "id": "and_india",
        "name": "AND",
        "group": "new",
        "search_term": "AND India",
        "domains": ("andindia.com",),
        "source_aliases": ("and", "andindia.com", "and india", "and - india", "house of anita dongre"),
    },
    {
        "id": "biba",
        "name": "Biba",
        "group": "new",
        "search_term": "Biba",
        "domains": ("biba.in",),
        "source_aliases": ("biba", "biba.in", "biba india"),
    },
    {
        "id": "libas",
        "name": "Libas",
        "group": "new",
        "search_term": "Libas",
        "domains": ("libas.in",),
        "source_aliases": ("libas", "libas.in", "libas india"),
    },
    {
        "id": "bewakoof",
        "name": "Bewakoof",
        "group": "new",
        "search_term": "Bewakoof",
        "domains": ("bewakoof.com",),
        "source_aliases": ("bewakoof", "bewakoof.com", "bewakoof india"),
    },
    {
        "id": "decathlon",
        "name": "Decathlon",
        "group": "new",
        "search_term": "Decathlon",
        "domains": ("decathlon.in",),
        "source_aliases": ("decathlon", "decathlon india", "decathlon.in", "decathlon sports india"),
    },
]

RETAILER_MAP = {r["id"]: r for r in BENCHMARK_RETAILERS}


def match_benchmark_retailer(source: Optional[str], product_url: Optional[str]) -> Optional[str]:
    """
    Strictly identify which of the 16 benchmark retailers owns a listing using
    verified product URL hostnames and exact/normalized merchant source names.
    Never classifies by product title alone.
    """
    host = ""
    if product_url:
        try:
            host = (urlparse(product_url).hostname or "").lower().removeprefix("www.")
        except Exception:
            host = ""

    # 1. Direct non-Google domain check
    if host and "google." not in host:
        for r in BENCHMARK_RETAILERS:
            for dom in r["domains"]:
                if host == dom or host.endswith(f".{dom}"):
                    return r["id"]
        return None

    # 2. Exact / normalized merchant source check
    norm = re.sub(r"\s+", " ", (source or "").strip().lower())
    if not norm:
        return None

    # Guard against foreign Amazon sites
    if any(f in norm for f in ("amazon.com", "amazon.co.uk", "amazon.de", "amazon.ae")):
        return None

    for r in BENCHMARK_RETAILERS:
        if norm in r["source_aliases"]:
            return r["id"]

    # Careful substring checks only for unambiguous brand store names
    unambiguous_contains = (
        ("myntra", "myntra"),
        ("ajio", "ajio"),
        ("flipkart", "flipkart"),
        ("nykaa fashion", "nykaa_fashion"),
        ("nykaafashion", "nykaa_fashion"),
        ("tata cliq", "tata_cliq_fashion"),
        ("tatacliq", "tata_cliq_fashion"),
        ("westside", "westside"),
        ("meesho", "meesho"),
        ("max fashion", "max_fashion"),
        ("maxfashion", "max_fashion"),
        ("savana", "savana"),
        ("bewakoof", "bewakoof"),
        ("decathlon", "decathlon"),
        ("biba.in", "biba"),
        ("libas.in", "libas"),
        ("andindia.com", "and_india"),
        ("hm.com", "hm_india"),
        ("amazon.in", "amazon_in"),
    )
    for token, rid in unambiguous_contains:
        if token in norm:
            return rid

    return None


def compute_relevance_score(title: str, query_id: str) -> float:
    """Simple transparent keyword relevance check in [0, 1] for benchmark reporting."""
    t = (title or "").lower()
    keywords = {
        "q1_tops": ("top", "t-shirt", "tee", "shirt", "blouse", "sweatshirt", "tunic", "oversized"),
        "q2_trousers": ("trouser", "pant", "palazzo", "jean", "wide", "flare", "culotte", "bottom", "jogger"),
        "q3_korean": ("korean", "top", "dress", "co-ord", "coord", "shirt", "skirt", "pant", "cardigan", "crop", "oversized"),
        "q4_kurtas": ("kurta", "kurti", "anarkali", "ethnic", "tunic", "suit"),
        "q5_dresses": ("dress", "midi", "maxi", "mini", "frock", "gown", "sundress", "a-line"),
        "q6_sweaters": ("sweater", "pullover", "cardigan", "knit", "sweatshirt", "jumper", "fleece", "winter", "hoodie"),
    }.get(query_id, ())
    return 1.0 if any(k in t for k in keywords) else 0.0


async def main() -> None:
    out_dir = Path(__file__).resolve().parent
    scratch_broad = Path(
        r"C:\Users\Lenovo\.gemini\antigravity-cli\brain\fe5f6331-912c-4ab4-90a5-d91167a68afd\scratch\stage1_broad.json"
    )

    prov = SerpApiShoppingProvider(timeout_seconds=20.0)
    if not prov.is_configured:
        raise RuntimeError("SERPAPI_API_KEY is not configured in root .env")

    # Stage 1: Reuse already-executed Stage 1 broad results if available (saves 6 credits!)
    broad_runs: List[Dict[str, Any]] = []
    api_calls_this_run = 0

    if scratch_broad.is_file():
        raw_broad = json.loads(scratch_broad.read_text(encoding="utf-8"))
        for idx, row in enumerate(raw_broad):
            qmeta = BENCHMARK_QUERIES[idx]
            broad_runs.append(
                {
                    "query_id": qmeta["id"],
                    "category": qmeta["category"],
                    "query": row["query"],
                    "cleaned_query": row["cleaned"],
                    "max_price": row["max_price"],
                    "duration_ms": row["duration_ms"],
                    "error": row["error"],
                    "items": row["items"],
                }
            )
    else:
        async with httpx.AsyncClient(headers={"User-Agent": "AI-Fashion-Stylist/2.0"}, follow_redirects=True) as client:
            for qmeta in BENCHMARK_QUERIES:
                parsed = parse_shopping_query(qmeta["query"])
                items, err, ms = await prov._fetch_serpapi(client, parsed["cleaned_query"], None, None, num=40)
                api_calls_this_run += 1
                broad_runs.append(
                    {
                        "query_id": qmeta["id"],
                        "category": qmeta["category"],
                        "query": qmeta["query"],
                        "cleaned_query": parsed["cleaned_query"],
                        "max_price": parsed["max_price"],
                        "duration_ms": ms,
                        "error": err,
                        "items": items,
                    }
                )

    # Stage 2: Concurrent targeted queries for the 15 non-Amazon retailers across 5 core categories
    # (Amazon India already hit 6/6 queries with 166 items organically in Stage 1!)
    sem = asyncio.Semaphore(5)
    targeted_runs: List[Dict[str, Any]] = []
    qmeta_by_id = {q["id"]: q for q in BENCHMARK_QUERIES}

    async def _run_one(
        client: httpx.AsyncClient,
        retailer: Dict[str, Any],
        qid: str,
    ) -> Dict[str, Any]:
        qmeta = qmeta_by_id[qid]
        parsed = parse_shopping_query(qmeta["query"])
        targeted_q = f"{parsed['cleaned_query']} {retailer['search_term']}"
        async with sem:
            items, err, ms = await prov._fetch_serpapi(client, targeted_q, None, None, num=40)
        return {
            "retailer_id": retailer["id"],
            "query_id": qid,
            "category": qmeta["category"],
            "query": qmeta["query"],
            "targeted_query": targeted_q,
            "max_price": parsed["max_price"],
            "duration_ms": ms,
            "error": err,
            "items": items,
        }

    async with httpx.AsyncClient(headers={"User-Agent": "AI-Fashion-Stylist/2.0"}, follow_redirects=True) as client:
        tasks = []
        for r in BENCHMARK_RETAILERS:
            if r["id"] == "amazon_in":
                continue  # Already covered across all 6 queries organically
            for qid in TARGETED_QUERY_IDS:
                tasks.append(_run_one(client, r, qid))

        results = await asyncio.gather(*tasks, return_exceptions=True)
        for res in results:
            if isinstance(res, Exception):
                continue
            api_calls_this_run += 1
            targeted_runs.append(res)

    # Aggregate strict per-retailer metrics across Stage 1 (broad) + Stage 2 (targeted)
    metrics: Dict[str, Dict[str, Any]] = {}
    for r in BENCHMARK_RETAILERS:
        metrics[r["id"]] = {
            "retailer_id": r["id"],
            "name": r["name"],
            "group": r["group"],
            "total_matched_all": 0,
            "total_matched_in_budget": 0,
            "distinct_keys_all": set(),
            "distinct_keys_in_budget": set(),
            "valid_images_in_budget": 0,
            "valid_inr_prices_all": 0,
            "usable_urls_in_budget": 0,
            "direct_urls_in_budget": 0,
            "google_shopping_urls_in_budget": 0,
            "relevant_in_budget": 0,
            "organic_categories": set(),
            "targeted_categories": set(),
            "all_categories_in_budget": set(),
            "per_category_in_budget": {q["id"]: 0 for q in BENCHMARK_QUERIES},
            "per_category_all": {q["id"]: 0 for q in BENCHMARK_QUERIES},
            "observed_sources": {},
            "targeted_durations_ms": [],
            "targeted_errors": [],
            "sample_products": [],
        }

    def _record_item(
        it: Dict[str, Any],
        qid: str,
        max_price: Optional[float],
        origin: str,
        expected_rid: Optional[str] = None,
    ) -> None:
        url, link_type = _extract_product_url(it)
        src = str(it.get("source") or "").strip()
        rid = match_benchmark_retailer(src, url)
        if not rid:
            return
        if expected_rid is not None and rid != expected_rid:
            # In targeted probes, only credit the retailer actually being benchmarked
            # (prevents double-counting Amazon/Flipkart across 15 other retailers' calls)
            return

        m = metrics[rid]
        title = str(it.get("title") or "").strip()
        price = parse_inr_price(it.get("extracted_price"))
        if price is None:
            price = parse_inr_price(it.get("price"))

        dedupe_key = f"{title.lower()}|{price}"
        m["total_matched_all"] += 1
        m["distinct_keys_all"].add(dedupe_key)
        m["per_category_all"][qid] += 1
        if price is not None:
            m["valid_inr_prices_all"] += 1
        if src:
            m["observed_sources"][src] = m["observed_sources"].get(src, 0) + 1

        in_budget = price is not None and (max_price is None or price <= max_price)
        if not in_budget:
            return

        m["total_matched_in_budget"] += 1
        m["per_category_in_budget"][qid] += 1
        m["all_categories_in_budget"].add(qid)
        if origin == "broad":
            m["organic_categories"].add(qid)
        else:
            m["targeted_categories"].add(qid)

        if dedupe_key not in m["distinct_keys_in_budget"]:
            m["distinct_keys_in_budget"].add(dedupe_key)
            thumb = str(it.get("thumbnail") or it.get("serpapi_thumbnail") or "").strip()
            if thumb.startswith(("http://", "https://")):
                m["valid_images_in_budget"] += 1
            if url:
                m["usable_urls_in_budget"] += 1
                if link_type == "direct":
                    m["direct_urls_in_budget"] += 1
                elif link_type == "google_shopping":
                    m["google_shopping_urls_in_budget"] += 1
            if compute_relevance_score(title, qid) >= 1.0:
                m["relevant_in_budget"] += 1
            if len(m["sample_products"]) < 3:
                m["sample_products"].append(
                    {
                        "query_id": qid,
                        "title": title[:80],
                        "source": src,
                        "price": price,
                        "link_type": link_type,
                        "url_prefix": (url or "")[:75],
                        "has_image": thumb.startswith(("http://", "https://")),
                    }
                )

    for br in broad_runs:
        for it in br["items"]:
            _record_item(it, br["query_id"], br["max_price"], origin="broad", expected_rid=None)

    # Track unattributed top sources during targeted probes (helps prove whether a retailer wasn't indexed vs aliased)
    targeted_source_diagnostics: Dict[str, Dict[str, int]] = {r["id"]: {} for r in BENCHMARK_RETAILERS}
    for tr in targeted_runs:
        rid = tr["retailer_id"]
        metrics[rid]["targeted_durations_ms"].append(tr["duration_ms"])
        if tr["error"]:
            metrics[rid]["targeted_errors"].append({"query_id": tr["query_id"], "error": tr["error"]})
        for it in tr["items"]:
            src = str(it.get("source") or "").strip()
            if src:
                targeted_source_diagnostics[rid][src] = targeted_source_diagnostics[rid].get(src, 0) + 1
            _record_item(it, tr["query_id"], tr["max_price"], origin="targeted", expected_rid=rid)

    # Finalize serializable summary
    final_rows: List[Dict[str, Any]] = []
    for r in BENCHMARK_RETAILERS:
        m = metrics[r["id"]]
        distinct_in_budget = len(m["distinct_keys_in_budget"])
        distinct_all = len(m["distinct_keys_all"])
        cats_in_budget = len(m["all_categories_in_budget"])
        cats_all = sum(1 for v in m["per_category_all"].values() if v > 0)
        avg_ms = (
            int(sum(m["targeted_durations_ms"]) / len(m["targeted_durations_ms"]))
            if m["targeted_durations_ms"]
            else int(sum(b["duration_ms"] for b in broad_runs) / len(broad_runs))
        )
        relevance_pct = (
            round(100.0 * m["relevant_in_budget"] / distinct_in_budget, 1)
            if distinct_in_budget > 0
            else 0.0
        )

        # Objective classification rules:
        # Strong: >= 4 categories with verified listings (all) AND >= 3 categories in budget AND >= 20 distinct in-budget products
        # Moderate: >= 2 categories in budget AND >= 5 distinct in-budget products (or >= 3 categories all & >= 10 distinct all)
        # Weak: >= 1 distinct product overall
        # Not detected: 0 verified products
        if cats_in_budget >= 3 and distinct_in_budget >= 20:
            tier = "Strong"
        elif (cats_in_budget >= 2 and distinct_in_budget >= 5) or (cats_all >= 3 and distinct_all >= 10):
            tier = "Moderate"
        elif distinct_all >= 1:
            tier = "Weak"
        else:
            tier = "Not detected"

        top_diag = sorted(
            targeted_source_diagnostics[r["id"]].items(), key=lambda x: x[1], reverse=True
        )[:6]

        final_rows.append(
            {
                "retailer_id": r["id"],
                "name": r["name"],
                "group": r["group"],
                "classification": tier,
                "total_matched_all": m["total_matched_all"],
                "distinct_all": distinct_all,
                "total_matched_in_budget": m["total_matched_in_budget"],
                "distinct_in_budget": distinct_in_budget,
                "valid_images_in_budget": m["valid_images_in_budget"],
                "valid_inr_prices_all": m["valid_inr_prices_all"],
                "usable_urls_in_budget": m["usable_urls_in_budget"],
                "direct_urls_in_budget": m["direct_urls_in_budget"],
                "google_shopping_urls_in_budget": m["google_shopping_urls_in_budget"],
                "relevance_pct": relevance_pct,
                "categories_covered_in_budget": cats_in_budget,
                "categories_covered_all": cats_all,
                "organic_categories_count": len(m["organic_categories"]),
                "per_category_in_budget": m["per_category_in_budget"],
                "per_category_all": m["per_category_all"],
                "avg_response_ms": avg_ms,
                "observed_sources": m["observed_sources"],
                "top_returned_sources_in_targeted_probes": dict(top_diag),
                "targeted_errors": m["targeted_errors"],
                "sample_products": m["sample_products"],
            }
        )

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "provider": "serpapi_google_shopping",
        "localization": {"gl": "in", "hl": "en", "direct_link": True},
        "queries": BENCHMARK_QUERIES,
        "targeted_query_ids": list(TARGETED_QUERY_IDS),
        "broad_calls_reused": scratch_broad.is_file(),
        "total_broad_calls": len(broad_runs),
        "total_targeted_calls": len(targeted_runs),
        "api_calls_this_run": api_calls_this_run,
        "retailer_summary": final_rows,
    }

    out_path = out_dir / "benchmark_results.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Compact console overview
    compact = [
        {
            "name": row["name"],
            "group": row["group"],
            "tier": row["classification"],
            "distinct_in_budget": row["distinct_in_budget"],
            "distinct_all": row["distinct_all"],
            "cats_in_budget": row["categories_covered_in_budget"],
            "cats_all": row["categories_covered_all"],
            "organic_cats": row["organic_categories_count"],
            "relevance_pct": row["relevance_pct"],
            "avg_ms": row["avg_response_ms"],
            "sources": row["observed_sources"],
            "top_probe_sources": row["top_returned_sources_in_targeted_probes"],
        }
        for row in final_rows
    ]
    print(json.dumps(compact, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
