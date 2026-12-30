"""
AI Fashion Stylist — Multi-Provider API Evaluation Benchmark Runner
Evaluates OpenWeb Ninja (Product Search v2, Amazon Data, Web Search) against
our saved SerpApi Google Shopping India benchmark dataset.

STRICT READ-ONLY EVALUATION:
- Never modifies application code, provider logic, frontend, or .env.
- Never prints, logs, or writes API keys.
- Reuses saved SerpApi benchmark data (0 extra SerpApi credits consumed).
- Paces OpenWeb Ninja calls (>= 1.2s spacing) to respect free-plan 1 req/s limit.

Usage:
    .\.venv\Scripts\python.exe reports\provider_evaluation\run_provider_benchmark.py
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import parse_qs, urlparse

import httpx

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.shopping.env import load_project_env
from backend.shopping.retailers import parse_inr_price, parse_shopping_query
from reports.shopping_retailer_benchmark.run_benchmark import (
    BENCHMARK_RETAILERS,
    match_benchmark_retailer,
)

ENDPOINT_PRODUCT_SEARCH = "https://api.openwebninja.com/realtime-product-search/v2/search"
ENDPOINT_AMAZON_DATA = "https://api.openwebninja.com/realtime-amazon-data/search"
ENDPOINT_WEB_SEARCH = "https://api.openwebninja.com/realtime-web-search/search"

API_A_QUERIES = [
    {"id": "a1_sweater", "query": "Women's oversized beige sweater under ₹1,000"},
    {"id": "a2_trousers", "query": "Women's black wide-leg trousers under ₹1,500"},
    {"id": "a3_korean_tops", "query": "Korean-style women's college tops under ₹800"},
    {"id": "a4_dresses", "query": "Women's casual dresses under ₹1,500"},
    {"id": "a5_kurtas", "query": "Women's ethnic kurtas under ₹1,000"},
]

API_B_QUERIES = [
    {"id": "b1_sweater", "query": "Women's oversized beige sweater"},
    {"id": "b2_trousers", "query": "Women's wide-leg black trousers"},
    {"id": "b3_college_tops", "query": "Women's casual college tops"},
]

API_C_QUERIES = [
    {"id": "c1_myntra", "target_domain": "myntra.com", "query": "site:myntra.com women's oversized beige sweater"},
    {"id": "c2_ajio", "target_domain": "ajio.com", "query": "site:ajio.com women's black wide-leg trousers"},
    {"id": "c3_tatacliq", "target_domain": "tatacliq.com", "query": "site:tatacliq.com women's casual dresses"},
    {"id": "c4_nykaa", "target_domain": "nykaafashion.com", "query": "site:nykaafashion.com women's tops"},
    {"id": "c5_biba", "target_domain": "biba.in", "query": "site:biba.in women's ethnic kurtas"},
    {"id": "c6_college", "target_domain": None, "query": "Indian fashion retailers women's college outfits under ₹2,000"},
]

SAFE_HEADER_KEYS = (
    "x-ratelimit-limit",
    "x-ratelimit-remaining",
    "x-ratelimit-reset",
    "x-credits-remaining",
    "x-credits-used",
    "retry-after",
)

STOP_WORDS = {
    "women", "womens", "women's", "for", "with", "and", "the", "a", "an", "in", "of", "on", "to", "by", "at",
}


def _safe_headers(headers: httpx.Headers) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for k, v in headers.items():
        kl = k.lower()
        if any(kl.startswith(p) or kl == p for p in ("x-ratelimit", "x-credit", "retry-after", "x-quota")):
            out[kl] = v
    return out


def _normalize_url(url: Optional[str]) -> str:
    if not url or not isinstance(url, str):
        return ""
    try:
        p = urlparse(url.strip())
        host = (p.hostname or "").lower().removeprefix("www.")
        path = p.path.rstrip("/")
        if not host:
            return ""
        return f"{host}{path}".lower()
    except Exception:
        return ""


def _extract_asin(url: Optional[str], raw_asin: Optional[str] = None) -> Optional[str]:
    if raw_asin and re.fullmatch(r"[A-Z0-9]{10}", str(raw_asin).strip().upper()):
        return str(raw_asin).strip().upper()
    if not url:
        return None
    m = re.search(r"/(?:dp|gp/product)/([A-Z0-9]{10})(?:[/?]|$)", str(url), re.IGNORECASE)
    return m.group(1).upper() if m else None


def _is_direct_merchant_url(url: Optional[str]) -> bool:
    if not url or not isinstance(url, str) or not url.startswith(("http://", "https://")):
        return False
    host = (urlparse(url).hostname or "").lower()
    if not host:
        return False
    return "google." not in host and "openwebninja." not in host


def _has_affiliate_or_tracking_params(url: Optional[str]) -> bool:
    if not url:
        return False
    qs = parse_qs(urlparse(url).query)
    tracking_keys = {"tag", "ref", "utm_source", "utm_medium", "utm_campaign", "ascsubtag", "linkcode", "aff_id"}
    return any(k.lower() in tracking_keys for k in qs.keys()) or "/ref=" in url.lower()


def _title_tokens(title: Optional[str]) -> Set[str]:
    if not title:
        return set()
    cleaned = re.sub(r"[^a-z0-9\s]", " ", title.lower())
    return {t for t in cleaned.split() if len(t) > 1 and t not in STOP_WORDS}


def _jaccard(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


def _classify_web_url(url: str) -> str:
    """Classify a retailer URL as a direct product page vs category/search/listing page."""
    if not url or not url.startswith(("http://", "https://")):
        return "other"
    p = urlparse(url)
    host = (p.hostname or "").lower().removeprefix("www.")
    path = p.path.lower().strip("/")

    if "myntra.com" in host:
        return "product_page" if ("/buy" in p.path.lower() or re.search(r"/\d{6,}(?:/|$)", path)) else "category_or_search"
    if "ajio.com" in host:
        return "product_page" if "/p/" in p.path.lower() else "category_or_search"
    if "tatacliq.com" in host:
        return "product_page" if ("/p-mp" in p.path.lower() or "/p/" in p.path.lower()) else "category_or_search"
    if "nykaafashion.com" in host:
        return "product_page" if "/p/" in p.path.lower() else "category_or_search"
    if "biba.in" in host:
        return "product_page" if path.endswith(".html") and "/p" in f"/{path}" or re.search(r"[a-z0-9-]+-[a-z0-9]{6,}\.html$", path) else (
            "product_page" if "/products/" in p.path.lower() else "category_or_search"
        )
    if "amazon.in" in host:
        return "product_page" if ("/dp/" in p.path.lower() or "/gp/product/" in p.path.lower()) else "category_or_search"
    if "meesho.com" in host:
        return "product_page" if "/p/" in p.path.lower() else "category_or_search"
    if "westside.com" in host or "savana.com" in host:
        return "product_page" if ("/products/" in p.path.lower() or "/details/" in p.path.lower() or "/product/" in p.path.lower()) else "category_or_search"
    if any(seg in p.path.lower() for seg in ("/p/", "/dp/", "/product/", "/products/", "/buy")):
        return "product_page"
    return "category_or_search"


def _detect_currency(raw_price: Any, explicit_currency: Optional[str] = None) -> Optional[str]:
    if explicit_currency:
        return str(explicit_currency).strip().upper()
    if raw_price is None:
        return None
    s = str(raw_price)
    if "₹" in s or "INR" in s.upper() or re.search(r"\bRS\.?\b", s, re.IGNORECASE):
        return "INR"
    if "$" in s or "USD" in s.upper():
        return "USD"
    if "£" in s or "GBP" in s.upper():
        return "GBP"
    if "€" in s or "EUR" in s.upper():
        return "EUR"
    return None


def _get_json(
    client: httpx.Client,
    url: str,
    api_key: str,
    params: Dict[str, Any],
    timeout: float = 25.0,
) -> Tuple[int, Optional[Dict[str, Any]], int, Dict[str, str], Optional[str]]:
    t0 = time.perf_counter()
    try:
        resp = client.get(url, headers={"x-api-key": api_key}, params=params, timeout=timeout)
        ms = int((time.perf_counter() - t0) * 1000)
        hdrs = _safe_headers(resp.headers)
        try:
            body = resp.json()
        except Exception:
            body = {"raw_text": resp.text[:400]}
        err_msg = None
        if resp.status_code >= 400:
            if isinstance(body, dict):
                e = body.get("error")
                if isinstance(e, dict):
                    err_msg = str(e.get("message") or e)
                elif e:
                    err_msg = str(e)
                else:
                    err_msg = str(body.get("message") or f"HTTP {resp.status_code}")
            else:
                err_msg = f"HTTP {resp.status_code}"
        return resp.status_code, body, ms, hdrs, err_msg
    except Exception as exc:
        ms = int((time.perf_counter() - t0) * 1000)
        return 0, None, ms, {}, f"{type(exc).__name__}: {exc}"


def _load_serpapi_baseline() -> List[Dict[str, Any]]:
    """
    Load previously saved SerpApi Google Shopping India items (0 extra SerpApi credits).
    Combines scratch stage1_broad.json (full 240 raw organic items) + benchmark_results.json samples.
    """
    baseline: List[Dict[str, Any]] = []
    seen: Set[str] = set()

    scratch_broad = Path(
        r"C:\Users\Lenovo\.gemini\antigravity-cli\brain\fe5f6331-912c-4ab4-90a5-d91167a68afd\scratch\stage1_broad.json"
    )
    if scratch_broad.is_file():
        broad_data = json.loads(scratch_broad.read_text(encoding="utf-8"))
        for row in broad_data:
            q = row.get("query", "")
            for it in row.get("items", []):
                title = str(it.get("title") or "").strip()
                url = str(it.get("link") or it.get("product_link") or "").strip()
                src = str(it.get("source") or "").strip()
                price = parse_inr_price(it.get("extracted_price")) or parse_inr_price(it.get("price"))
                rid = match_benchmark_retailer(src, url)
                key = f"{title.lower()}|{src.lower()}|{price}"
                if not title or key in seen:
                    continue
                seen.add(key)
                baseline.append(
                    {
                        "provider": "serpapi_google_shopping",
                        "query": q,
                        "title": title,
                        "brand": None,
                        "retailer_id": rid,
                        "store": src,
                        "price": price,
                        "currency": "INR" if price is not None else None,
                        "url": url,
                        "norm_url": _normalize_url(url),
                        "asin": _extract_asin(url),
                        "is_direct_url": _is_direct_merchant_url(url),
                        "has_image": str(it.get("thumbnail") or "").startswith("http"),
                        "tokens": _title_tokens(title),
                    }
                )

    bench_path = REPO_ROOT / "reports" / "shopping_retailer_benchmark" / "benchmark_results.json"
    if bench_path.is_file():
        bench = json.loads(bench_path.read_text(encoding="utf-8"))
        for rrow in bench.get("retailer_summary", []):
            rid = rrow.get("retailer_id")
            for sp in rrow.get("sample_products", []):
                title = str(sp.get("title") or "").strip()
                src = str(sp.get("source") or "").strip()
                price = sp.get("price")
                url = str(sp.get("url_prefix") or "")
                key = f"{title.lower()}|{src.lower()}|{price}"
                if not title or key in seen:
                    continue
                seen.add(key)
                baseline.append(
                    {
                        "provider": "serpapi_google_shopping",
                        "query": sp.get("query_id", ""),
                        "title": title,
                        "brand": None,
                        "retailer_id": rid,
                        "store": src,
                        "price": price,
                        "currency": "INR" if price is not None else None,
                        "url": url,
                        "norm_url": _normalize_url(url),
                        "asin": _extract_asin(url),
                        "is_direct_url": False,
                        "has_image": bool(sp.get("has_image")),
                        "tokens": _title_tokens(title),
                    }
                )

    return baseline


def _classify_against_pool(
    cand: Dict[str, Any],
    pool: List[Dict[str, Any]],
) -> Tuple[str, Optional[str]]:
    """
    Classify candidate against an existing product pool:
    - exact_duplicate
    - same_product_different_retailer
    - similar_product
    - uncertain_match
    - unique_product
    """
    cand_asin = cand.get("asin")
    cand_norm_url = cand.get("norm_url") or ""
    cand_tokens = cand.get("tokens") or set()
    cand_price = cand.get("price")
    cand_retailer = cand.get("retailer_id") or (cand.get("store") or "").lower()

    best_sim = 0.0
    best_ref: Optional[Dict[str, Any]] = None

    for ref in pool:
        # 1. Exact ASIN match
        if cand_asin and ref.get("asin") and cand_asin == ref["asin"]:
            return "exact_duplicate", f"ASIN:{cand_asin}"

        # 2. Exact normalized non-Google URL match
        ref_url = ref.get("norm_url") or ""
        if (
            cand_norm_url
            and ref_url
            and "google." not in cand_norm_url
            and cand_norm_url == ref_url
        ):
            return "exact_duplicate", f"URL:{cand_norm_url[:50]}"

        sim = _jaccard(cand_tokens, ref.get("tokens") or set())
        if sim > best_sim:
            best_sim = sim
            best_ref = ref

    if best_ref is None:
        return "unique_product", None

    ref_retailer = best_ref.get("retailer_id") or (best_ref.get("store") or "").lower()
    ref_price = best_ref.get("price")
    same_retailer = bool(cand_retailer and ref_retailer and cand_retailer == ref_retailer)
    price_close = (
        cand_price is not None
        and ref_price is not None
        and (abs(cand_price - ref_price) <= max(15.0, 0.12 * max(cand_price, ref_price)))
    )

    if best_sim >= 0.85 and same_retailer and price_close:
        return "exact_duplicate", f"title+retailer+price({best_sim:.2f})"
    if best_sim >= 0.80 and not same_retailer and price_close:
        return "same_product_different_retailer", f"title+price({best_sim:.2f})"
    if best_sim >= 0.72:
        return "uncertain_match", f"title_only({best_sim:.2f})"
    if best_sim >= 0.45:
        return "similar_product", f"jaccard({best_sim:.2f})"
    return "unique_product", None


def main() -> None:
    load_project_env()
    ow_key = os.environ.get("OPENWEBNINJA_API_KEY", "").strip()
    if not ow_key:
        raise RuntimeError("OPENWEBNINJA_API_KEY is missing in root .env")

    serpapi_baseline = _load_serpapi_baseline()
    serp_bench_file = REPO_ROOT / "reports" / "shopping_retailer_benchmark" / "benchmark_results.json"
    serp_bench_meta = (
        json.loads(serp_bench_file.read_text(encoding="utf-8"))
        if serp_bench_file.is_file()
        else {}
    )

    report: Dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "key_metadata": {
            "openwebninja_key_present": True,
            "openwebninja_key_length": len(ow_key),
            "serpapi_baseline_items_loaded": len(serpapi_baseline),
            "serpapi_extra_credits_spent": 0,
        },
        "api_a_product_search": {"endpoint": ENDPOINT_PRODUCT_SEARCH, "calls": [], "requests_made": 0},
        "api_b_amazon_data": {"endpoint": ENDPOINT_AMAZON_DATA, "calls": [], "requests_made": 0},
        "api_c_web_search": {"endpoint": ENDPOINT_WEB_SEARCH, "calls": [], "requests_made": 0},
        "deduplication_analysis": {},
        "serpapi_saved_reference_summary": {
            "total_broad_calls": serp_bench_meta.get("total_broad_calls"),
            "total_targeted_calls": serp_bench_meta.get("total_targeted_calls"),
            "retailer_count": len(serp_bench_meta.get("retailer_summary", [])),
        },
    }

    normalized_a: List[Dict[str, Any]] = []
    normalized_b: List[Dict[str, Any]] = []
    normalized_c: List[Dict[str, Any]] = []

    with httpx.Client(follow_redirects=True) as client:
        # =====================================================================
        # API A: Real-Time Product Search v2 (5 queries)
        # =====================================================================
        api_a_blocked = False
        for idx, qitem in enumerate(API_A_QUERIES):
            if api_a_blocked:
                break
            if idx > 0:
                time.sleep(1.25)

            parsed = parse_shopping_query(qitem["query"])
            params = {
                "q": parsed["cleaned_query"],
                "country": "in",
                "language": "en",
                "limit": 20,
            }
            status, body, ms, hdrs, err = _get_json(client, ENDPOINT_PRODUCT_SEARCH, ow_key, params)
            report["api_a_product_search"]["requests_made"] += 1

            # Extract products list cleanly across possible v2 payload shapes
            data_node = body.get("data") if isinstance(body, dict) else None
            raw_prods: List[Dict[str, Any]] = []
            if isinstance(data_node, dict) and isinstance(data_node.get("products"), list):
                raw_prods = data_node["products"]
            elif isinstance(data_node, list):
                raw_prods = data_node
            elif isinstance(body, dict) and isinstance(body.get("products"), list):
                raw_prods = body["products"]

            parsed_items: List[Dict[str, Any]] = []
            stores_seen: Dict[str, int] = {}
            retailers_matched: Dict[str, int] = {}
            inr_count = 0
            in_budget_count = 0
            direct_url_count = 0
            valid_img_count = 0
            variant_count = 0
            rating_count = 0

            for p in raw_prods:
                if not isinstance(p, dict):
                    continue
                offer = p.get("offer") if isinstance(p.get("offer"), dict) else {}
                title = str(p.get("product_title") or p.get("title") or "").strip()
                desc = str(p.get("product_description") or p.get("description") or "").strip() or None
                photos = p.get("product_photos") if isinstance(p.get("product_photos"), list) else []
                img = str(photos[0] if photos else (p.get("thumbnail") or p.get("product_photo") or "")).strip()
                store = str(p.get("store_name") or offer.get("store_name") or p.get("source") or "").strip()
                offer_url = str(offer.get("offer_page_url") or p.get("offer_page_url") or "").strip()
                prod_url = str(p.get("product_page_url") or p.get("link") or "").strip()
                best_url = offer_url if _is_direct_merchant_url(offer_url) else (offer_url or prod_url)

                raw_price = offer.get("price") or p.get("price") or p.get("extracted_price")
                if not raw_price and isinstance(p.get("typical_price_range"), list) and p["typical_price_range"]:
                    raw_price = p["typical_price_range"][0]
                currency = _detect_currency(raw_price, p.get("currency"))
                price_val = parse_inr_price(raw_price) if currency in ("INR", None) else None

                rating = p.get("product_rating") if p.get("product_rating") is not None else p.get("rating")
                reviews = p.get("product_num_reviews") if p.get("product_num_reviews") is not None else p.get("review_count")
                attrs = p.get("product_attributes") if isinstance(p.get("product_attributes"), dict) else {}
                variants = p.get("product_variants") if isinstance(p.get("product_variants"), dict) else {}
                has_variants = bool(variants or any(k.lower() in ("color", "colour", "size") for k in attrs.keys()))

                brand = attrs.get("Brand") or p.get("brand") or None
                avail = p.get("shipping") or offer.get("shipping") or p.get("availability")
                rid = match_benchmark_retailer(store, best_url)
                is_direct = _is_direct_merchant_url(best_url)

                if store:
                    stores_seen[store] = stores_seen.get(store, 0) + 1
                if rid:
                    retailers_matched[rid] = retailers_matched.get(rid, 0) + 1
                if currency == "INR" and price_val is not None:
                    inr_count += 1
                    if parsed["max_price"] is None or price_val <= parsed["max_price"]:
                        in_budget_count += 1
                if is_direct:
                    direct_url_count += 1
                if img.startswith(("http://", "https://")):
                    valid_img_count += 1
                if has_variants:
                    variant_count += 1
                if rating is not None:
                    rating_count += 1

                norm_item = {
                    "provider": "openwebninja_product_search",
                    "query_id": qitem["id"],
                    "title": title,
                    "brand": str(brand) if brand else None,
                    "store": store,
                    "retailer_id": rid,
                    "description_len": len(desc) if desc else 0,
                    "price": price_val,
                    "raw_price": str(raw_price) if raw_price is not None else None,
                    "currency": currency,
                    "url": best_url,
                    "offer_page_url": offer_url,
                    "product_page_url": prod_url,
                    "norm_url": _normalize_url(best_url),
                    "asin": _extract_asin(best_url),
                    "is_direct_url": is_direct,
                    "has_image": img.startswith(("http://", "https://")),
                    "photo_count": len(photos) if photos else (1 if img.startswith("http") else 0),
                    "rating": rating,
                    "reviews": reviews,
                    "has_variants": has_variants,
                    "variant_keys": list(variants.keys())[:5] if variants else [],
                    "attribute_keys": list(attrs.keys())[:8],
                    "availability": str(avail) if avail is not None else None,
                    "tokens": _title_tokens(title),
                }
                parsed_items.append(norm_item)
                normalized_a.append(norm_item)

            report["api_a_product_search"]["calls"].append(
                {
                    "id": qitem["id"],
                    "query": qitem["query"],
                    "cleaned_query": parsed["cleaned_query"],
                    "max_price": parsed["max_price"],
                    "http_status": status,
                    "duration_ms": ms,
                    "error": err,
                    "rate_headers": hdrs,
                    "raw_count": len(raw_prods),
                    "inr_count": inr_count,
                    "in_budget_count": in_budget_count,
                    "valid_image_count": valid_img_count,
                    "direct_url_count": direct_url_count,
                    "rating_count": rating_count,
                    "variant_count": variant_count,
                    "stores_seen": stores_seen,
                    "benchmark_retailers_matched": retailers_matched,
                    "sample_raw_keys": list(raw_prods[0].keys()) if raw_prods else [],
                    "sample_offer_keys": list((raw_prods[0].get("offer") or {}).keys()) if raw_prods and isinstance(raw_prods[0].get("offer"), dict) else [],
                    "samples": [{k: v for k, v in it.items() if k != "tokens"} for it in parsed_items[:3]],
                }
            )
            if status in (401, 403):
                api_a_blocked = True

        # =====================================================================
        # API B: Real-Time Amazon Data (3 queries, country=IN)
        # =====================================================================
        api_b_blocked = False
        for idx, qitem in enumerate(API_B_QUERIES):
            if api_b_blocked:
                break
            time.sleep(1.25)

            params = {
                "query": qitem["query"],
                "country": "IN",
                "page": "1",
            }
            status, body, ms, hdrs, err = _get_json(client, ENDPOINT_AMAZON_DATA, ow_key, params)
            report["api_b_amazon_data"]["requests_made"] += 1

            data_node = body.get("data") if isinstance(body, dict) else None
            raw_prods = (
                data_node.get("products", [])
                if isinstance(data_node, dict) and isinstance(data_node.get("products"), list)
                else []
            )

            parsed_items = []
            inr_count = 0
            direct_amazon_in = 0
            valid_img_count = 0
            asin_count = 0
            rating_count = 0
            avail_count = 0
            variant_count = 0
            affiliate_count = 0

            for p in raw_prods:
                if not isinstance(p, dict):
                    continue
                asin = _extract_asin(p.get("product_url"), p.get("asin"))
                title = str(p.get("product_title") or p.get("title") or "").strip()
                url = str(p.get("product_url") or "").strip()
                img = str(p.get("product_photo") or "").strip()
                raw_price = p.get("product_price")
                currency = _detect_currency(raw_price, p.get("currency"))
                price_val = parse_inr_price(raw_price)
                rating = p.get("product_star_rating")
                reviews = p.get("product_num_ratings")
                avail = p.get("product_availability") or p.get("delivery")
                has_variants = bool(p.get("has_variations") or p.get("product_variations"))
                is_amz_in = "amazon.in" in (urlparse(url).hostname or "").lower()
                has_tracking = _has_affiliate_or_tracking_params(url)

                if asin:
                    asin_count += 1
                if currency == "INR" and price_val is not None:
                    inr_count += 1
                if is_amz_in:
                    direct_amazon_in += 1
                if img.startswith(("http://", "https://")):
                    valid_img_count += 1
                if rating is not None:
                    rating_count += 1
                if avail:
                    avail_count += 1
                if has_variants:
                    variant_count += 1
                if has_tracking:
                    affiliate_count += 1

                norm_item = {
                    "provider": "openwebninja_amazon_data",
                    "query_id": qitem["id"],
                    "asin": asin,
                    "title": title,
                    "brand": p.get("product_brand") or p.get("brand") or None,
                    "store": "Amazon.in" if is_amz_in else (urlparse(url).hostname or "Amazon"),
                    "retailer_id": "amazon_in" if is_amz_in else None,
                    "price": price_val,
                    "raw_price": str(raw_price) if raw_price is not None else None,
                    "currency": currency,
                    "original_price": p.get("product_original_price"),
                    "url": url,
                    "norm_url": _normalize_url(url),
                    "is_direct_url": is_amz_in,
                    "has_tracking_or_affiliate_params": has_tracking,
                    "has_image": img.startswith(("http://", "https://")),
                    "rating": rating,
                    "reviews": reviews,
                    "availability": str(avail) if avail else None,
                    "is_prime": p.get("is_prime"),
                    "is_best_seller": p.get("is_best_seller"),
                    "sales_volume": p.get("sales_volume"),
                    "has_variants": has_variants,
                    "tokens": _title_tokens(title),
                }
                parsed_items.append(norm_item)
                normalized_b.append(norm_item)

            report["api_b_amazon_data"]["calls"].append(
                {
                    "id": qitem["id"],
                    "query": qitem["query"],
                    "http_status": status,
                    "duration_ms": ms,
                    "error": err,
                    "rate_headers": hdrs,
                    "domain_returned": data_node.get("domain") if isinstance(data_node, dict) else None,
                    "total_products_reported": data_node.get("total_products") if isinstance(data_node, dict) else None,
                    "raw_count": len(raw_prods),
                    "asin_count": asin_count,
                    "inr_count": inr_count,
                    "direct_amazon_in_count": direct_amazon_in,
                    "valid_image_count": valid_img_count,
                    "rating_count": rating_count,
                    "availability_count": avail_count,
                    "variant_count": variant_count,
                    "tracking_param_count": affiliate_count,
                    "sample_raw_keys": list(raw_prods[0].keys()) if raw_prods else [],
                    "samples": [{k: v for k, v in it.items() if k != "tokens"} for it in parsed_items[:3]],
                }
            )
            if status in (401, 403):
                api_b_blocked = True

        # =====================================================================
        # API C: Real-Time Web Search (6 queries)
        # =====================================================================
        api_c_blocked = False
        web_query_param = "q"
        for idx, qitem in enumerate(API_C_QUERIES):
            if api_c_blocked:
                break
            time.sleep(1.25)

            params = {
                web_query_param: qitem["query"],
                "gl": "in",
                "hl": "en",
                "num": "10",
            }
            status, body, ms, hdrs, err = _get_json(client, ENDPOINT_WEB_SEARCH, ow_key, params)
            report["api_c_web_search"]["requests_made"] += 1

            # Handle parameter naming difference gracefully on first call only
            if idx == 0 and status == 400 and err and "query" in err.lower() and web_query_param == "q":
                time.sleep(1.25)
                web_query_param = "query"
                params = {"query": qitem["query"], "gl": "in", "hl": "en", "num": "10"}
                status, body, ms, hdrs, err = _get_json(client, ENDPOINT_WEB_SEARCH, ow_key, params)
                report["api_c_web_search"]["requests_made"] += 1

            data_node = body.get("data") if isinstance(body, dict) else None
            raw_results: List[Dict[str, Any]] = []
            if isinstance(data_node, dict):
                if isinstance(data_node.get("organic_results"), list):
                    raw_results = data_node["organic_results"]
                elif isinstance(data_node.get("results"), list):
                    raw_results = data_node["results"]
            elif isinstance(data_node, list):
                raw_results = data_node
            elif isinstance(body, dict) and isinstance(body.get("organic_results"), list):
                raw_results = body["organic_results"]

            parsed_items = []
            product_page_count = 0
            category_page_count = 0
            price_snippet_count = 0
            target_domain_hits = 0

            for r in raw_results:
                if not isinstance(r, dict):
                    continue
                title = str(r.get("title") or "").strip()
                url = str(r.get("url") or r.get("link") or "").strip()
                snippet = str(r.get("snippet") or r.get("description") or "").strip()
                domain = (urlparse(url).hostname or "").lower().removeprefix("www.")
                page_type = _classify_web_url(url)
                rid = match_benchmark_retailer(domain, url)

                # Extract INR price if present in snippet/title/rich extensions
                price_val = None
                pm = re.search(r"(?:₹|rs\.?|inr)\s*([\d,]+(?:\.\d{1,2})?)", f"{title} {snippet}", re.IGNORECASE)
                if pm:
                    price_val = parse_inr_price(pm.group(1))

                if page_type == "product_page":
                    product_page_count += 1
                else:
                    category_page_count += 1
                if price_val is not None:
                    price_snippet_count += 1
                if qitem["target_domain"] and qitem["target_domain"] in domain:
                    target_domain_hits += 1

                norm_item = {
                    "provider": "openwebninja_web_search",
                    "query_id": qitem["id"],
                    "title": title,
                    "url": url,
                    "domain": domain,
                    "retailer_id": rid,
                    "store": domain,
                    "page_type": page_type,
                    "snippet": snippet[:160],
                    "price": price_val,
                    "currency": "INR" if price_val is not None else None,
                    "norm_url": _normalize_url(url),
                    "asin": _extract_asin(url),
                    "is_direct_url": _is_direct_merchant_url(url),
                    "tokens": _title_tokens(title),
                }
                parsed_items.append(norm_item)
                if page_type == "product_page":
                    normalized_c.append(norm_item)

            report["api_c_web_search"]["calls"].append(
                {
                    "id": qitem["id"],
                    "query": qitem["query"],
                    "target_domain": qitem["target_domain"],
                    "http_status": status,
                    "duration_ms": ms,
                    "error": err,
                    "rate_headers": hdrs,
                    "raw_count": len(raw_results),
                    "product_page_count": product_page_count,
                    "category_or_search_count": category_page_count,
                    "target_domain_hits": target_domain_hits,
                    "price_in_snippet_count": price_snippet_count,
                    "sample_raw_keys": list(raw_results[0].keys()) if raw_results else [],
                    "samples": [{k: v for k, v in it.items() if k != "tokens"} for it in parsed_items[:4]],
                }
            )
            if status in (401, 403):
                api_c_blocked = True

    # =========================================================================
    # Cross-Provider Deduplication & Unique Contribution Analysis
    # =========================================================================
    def _summarize_dedupe(name: str, items: List[Dict[str, Any]], ref_pool: List[Dict[str, Any]]) -> Dict[str, Any]:
        counts = {
            "exact_duplicate": 0,
            "same_product_different_retailer": 0,
            "similar_product": 0,
            "uncertain_match": 0,
            "unique_product": 0,
        }
        # First deduplicate internally within provider
        internal_unique: List[Dict[str, Any]] = []
        internal_dupes = 0
        for it in items:
            cls_in, _ = _classify_against_pool(it, internal_unique)
            if cls_in == "exact_duplicate":
                internal_dupes += 1
            else:
                internal_unique.append(it)

        direct_unique = 0
        new_retailers: Set[str] = set()
        ref_retailers = {r.get("retailer_id") for r in ref_pool if r.get("retailer_id")}

        for it in internal_unique:
            cls, _ = _classify_against_pool(it, ref_pool)
            counts[cls] += 1
            if cls in ("unique_product", "similar_product") and it.get("is_direct_url"):
                direct_unique += 1
            if it.get("retailer_id") and it["retailer_id"] not in ref_retailers:
                new_retailers.add(it["retailer_id"])

        total_in = len(internal_unique)
        dup_pct = round(
            100.0 * (counts["exact_duplicate"] + counts["same_product_different_retailer"]) / total_in, 1
        ) if total_in else 0.0
        unique_pct = round(100.0 * counts["unique_product"] / total_in, 1) if total_in else 0.0

        return {
            "provider": name,
            "total_raw_items": len(items),
            "internal_duplicates": internal_dupes,
            "internal_unique_items": total_in,
            "vs_reference_breakdown": counts,
            "duplicate_pct_vs_reference": dup_pct,
            "strict_unique_pct_vs_reference": unique_pct,
            "direct_url_unique_contributions": direct_unique,
            "additional_benchmark_retailers": sorted(new_retailers),
        }

    # Progressive combination starting from SerpApi baseline
    dedupe_a_vs_serp = _summarize_dedupe("openwebninja_product_search", normalized_a, serpapi_baseline)
    pool_serp_a = serpapi_baseline + normalized_a
    dedupe_b_vs_serp = _summarize_dedupe("openwebninja_amazon_data", normalized_b, serpapi_baseline)
    dedupe_b_vs_serp_a = _summarize_dedupe("openwebninja_amazon_data_vs_serp+a", normalized_b, pool_serp_a)
    pool_serp_ab = pool_serp_a + normalized_b
    dedupe_c_vs_all = _summarize_dedupe("openwebninja_web_search_product_pages", normalized_c, pool_serp_ab)

    report["deduplication_analysis"] = {
        "serpapi_baseline_pool_size": len(serpapi_baseline),
        "api_a_vs_serpapi": dedupe_a_vs_serp,
        "api_b_vs_serpapi": dedupe_b_vs_serp,
        "api_b_vs_serpapi_plus_api_a": dedupe_b_vs_serp_a,
        "api_c_product_pages_vs_combined": dedupe_c_vs_all,
    }

    out_dir = Path(__file__).resolve().parent
    out_file = out_dir / "provider_benchmark_results.json"
    out_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Compact console summary (no secrets)
    summary = {
        "api_a": {
            "requests": report["api_a_product_search"]["requests_made"],
            "statuses": [c["http_status"] for c in report["api_a_product_search"]["calls"]],
            "counts": [c["raw_count"] for c in report["api_a_product_search"]["calls"]],
            "direct_urls": [c["direct_url_count"] for c in report["api_a_product_search"]["calls"]],
            "inr_counts": [c["inr_count"] for c in report["api_a_product_search"]["calls"]],
            "avg_ms": int(sum(c["duration_ms"] for c in report["api_a_product_search"]["calls"]) / max(1, len(report["api_a_product_search"]["calls"]))),
            "errors": [c["error"] for c in report["api_a_product_search"]["calls"] if c["error"]],
        },
        "api_b": {
            "requests": report["api_b_amazon_data"]["requests_made"],
            "statuses": [c["http_status"] for c in report["api_b_amazon_data"]["calls"]],
            "counts": [c["raw_count"] for c in report["api_b_amazon_data"]["calls"]],
            "direct_amazon_in": [c["direct_amazon_in_count"] for c in report["api_b_amazon_data"]["calls"]],
            "inr_counts": [c["inr_count"] for c in report["api_b_amazon_data"]["calls"]],
            "avg_ms": int(sum(c["duration_ms"] for c in report["api_b_amazon_data"]["calls"]) / max(1, len(report["api_b_amazon_data"]["calls"]))),
            "errors": [c["error"] for c in report["api_b_amazon_data"]["calls"] if c["error"]],
        },
        "api_c": {
            "requests": report["api_c_web_search"]["requests_made"],
            "statuses": [c["http_status"] for c in report["api_c_web_search"]["calls"]],
            "counts": [c["raw_count"] for c in report["api_c_web_search"]["calls"]],
            "product_pages": [c["product_page_count"] for c in report["api_c_web_search"]["calls"]],
            "category_pages": [c["category_or_search_count"] for c in report["api_c_web_search"]["calls"]],
            "avg_ms": int(sum(c["duration_ms"] for c in report["api_c_web_search"]["calls"]) / max(1, len(report["api_c_web_search"]["calls"]))),
            "errors": [c["error"] for c in report["api_c_web_search"]["calls"] if c["error"]],
        },
        "dedupe": report["deduplication_analysis"],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
