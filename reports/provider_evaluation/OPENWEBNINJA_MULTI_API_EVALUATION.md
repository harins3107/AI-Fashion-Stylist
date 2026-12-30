# AI Fashion Stylist — Multi-Provider API Evaluation Report
## OpenWeb Ninja (Product Search v2, Amazon Data, Web Search) vs. SerpApi Google Shopping

- **Date:** 2026-12-22
- **Evaluation Mode:** Strict Read-Only Benchmark (zero changes to application code, provider logic, frontend, `.env`, or dependencies)
- **Artifacts Created:**
  - Report: [OPENWEBNINJA_MULTI_API_EVALUATION.md](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/reports/provider_evaluation/OPENWEBNINJA_MULTI_API_EVALUATION.md)
  - Raw Dataset: [provider_benchmark_results.json](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/reports/provider_evaluation/provider_benchmark_results.json)
  - Reproducible Runner: [run_provider_benchmark.py](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/reports/provider_evaluation/run_provider_benchmark.py)
- **Baseline Reused:** [reports/shopping_retailer_benchmark/benchmark_results.json](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/reports/shopping_retailer_benchmark/benchmark_results.json) (`0` extra SerpApi credits consumed during this evaluation).

---

## 1. API Authentication & Subscription Status

All three OpenWeb Ninja APIs were verified live using `OPENWEBNINJA_API_KEY` read securely from the root `.env` (`length=50`, `ak_` prefix, never logged or displayed) via the documented `x-api-key` header.

| API | Endpoint | HTTP Status | Subscription Status | Errors |
|---|---|---:|---|---|
| **API A: Real-Time Product Search v2** | `GET https://api.openwebninja.com/realtime-product-search/v2/search` | `200 OK` (5/5) | **Active / Subscribed** | None |
| **API B: Real-Time Amazon Data** | `GET https://api.openwebninja.com/realtime-amazon-data/search` | `200 OK` (3/3) | **Active / Subscribed** | None |
| **API C: Real-Time Web Search** | `GET https://api.openwebninja.com/realtime-web-search/search` | `200 OK` (6/6) | **Active / Subscribed** | None |
| **Baseline: SerpApi Google Shopping** | `GET https://serpapi.com/search.json` | `200 OK` *(prior Phase 1 & 16-retailer benchmark)* | **Active / Subscribed** | Reused saved dataset (0 new calls) |

---

## 2. Official Endpoints & Documentation References

### A. OpenWeb Ninja Real-Time Product Search API (v2)
- **Endpoint & Method:** `GET https://api.openwebninja.com/realtime-product-search/v2/search`
- **Auth Header:** `x-api-key: <OPENWEBNINJA_API_KEY>`
- **Documented Parameters:** `q` *(required)*, `country` (ISO-2, e.g. `in`), `language` (`en`), `limit` (tested `20`), `page`, `sort_by`, `min_price`, `max_price`, `condition`.
- **Actual Observed Product Keys:** `product_id`, `product_title`, `price`, `original_price` *(when on sale)*, `product_page_url`, `on_sale`, `product_photos`, `store_name`, `has_multiple_offers`, `product_rating`, `product_num_reviews`, `shipping`.
- **Rate / Free Plan Limits (Published):** Free tier = `100 requests/month`, `1 req/sec` *(response headers did not expose remaining quota counters; exact remaining balance must be checked in dashboard)*.

### B. OpenWeb Ninja Real-Time Amazon Data API
- **Endpoint & Method:** `GET https://api.openwebninja.com/realtime-amazon-data/search`
- **Auth Header:** `x-api-key: <OPENWEBNINJA_API_KEY>`
- **Documented Parameters:** `query` *(required)*, `country` (`IN` verified for `www.amazon.in`), `page` *(required, e.g. `1`)*.
- **Actual Observed Product Keys:** `asin`, `product_title`, `product_price`, `unit_count`, `product_original_price`, `currency`, `product_star_rating`, `product_num_ratings`, `product_url`, `product_photo`, `product_num_offers`, `product_minimum_offer_price`, `is_best_seller`, `is_amazon_choice`, `is_prime`, `climate_pledge_friendly`, `sales_volume`, `delivery`, `coupon_text`, `has_variations`.
- **Rate / Free Plan Limits (Published):** Free tier = `100 requests/month`, `1 req/sec`. *(Note: OpenWeb Ninja docs caution some non-US marketplaces/endpoints may carry different credit weights on certain plans — verify exact credit deduction in your OpenWeb Ninja dashboard after these 3 `country=IN` calls).*

### C. OpenWeb Ninja Real-Time Web Search API
- **Endpoint & Method:** `GET https://api.openwebninja.com/realtime-web-search/search`
- **Auth Header:** `x-api-key: <OPENWEBNINJA_API_KEY>`
- **Documented Parameters:** `q` *(verified working)*, `gl` (`in`), `hl` (`en`), `num` (`1–300`, tested `10`), `start`, `location`, `device`.
- **Actual Observed Result Keys:** `title`, `url`, `snippet`, `displayed_link`, `domain`, `rating` *(occasional)*, `reviews` *(occasional)*, `video_thumbnail` *(occasional)*, `position`, `rank`.
- **Rate / Free Plan Limits (Published):** Free tier = `100 requests/month`, `1 req/sec`; Pro `$25/mo` (`10,000 reqs`), Ultra `$75/mo` (`50,000 reqs`), Mega `$150/mo` (`200,000 reqs`), Pay-As-You-Go `$0.005/req`.

---

## 3. Request & Credit Usage

| Provider / API | Requests Executed | Notes |
|---|---:|---|
| OpenWeb Ninja — Product Search v2 (API A) | **10** *(5 initial + 5 refresh after top-level `store_name` schema discovery)* | 1.25s pacing; 0 rate-limit errors |
| OpenWeb Ninja — Amazon Data (API B) | **3** | 1 call per benchmark query (`country=IN`) |
| OpenWeb Ninja — Web Search (API C) | **6** | 1 call per benchmark query (`gl=in`, `hl=en`, `num=10`) |
| SerpApi Google Shopping | **0** | Reused saved 16-retailer benchmark (`110` free searches still remaining) |

---

## 4. Individual API Test Results

### API A — Real-Time Product Search v2 (`country=in`, `language=en`, `limit=20`)

| Query | HTTP | Time | Raw Items | INR Prices | In-Budget | Valid Images | Direct Merchant URLs | Ratings | Shipping Info | Variants | Benchmark Retailers Detected |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1. Women's oversized beige sweater ≤₹1,000 | 200 | 3.1s* | 20 | 20/20 | 0/20* | 20/20 | **0/20** | 8/20 | 11/20 | 0/20 | `hm_india` (5), `myntra` (4), `amazon_in` (2), `ajio` (1) |
| 2. Women's black wide-leg trousers ≤₹1,500 | 200 | 1.3s* | 20 | 20/20 | 13/20 | 20/20 | **0/20** | 6/20 | 17/20 | 0/20 | `myntra` (6), `ajio` (3), `amazon_in` (2), `flipkart` (1), `tata_cliq_fashion` (1) |
| 3. Korean-style women's college tops ≤₹800 | 200 | 2.0s* | 20 | 20/20 | 14/20 | 20/20 | **0/20** | 0/20 | 18/20 | 0/20 | `amazon_in` (17), `meesho` (2) |
| 4. Women's casual dresses ≤₹1,500 | 200 | 4.3s* | 20 | 20/20 | 16/20 | 20/20 | **0/20** | 4/20 | 12/20 | 0/20 | `amazon_in` (12), `ajio` (2), `tata_cliq_fashion` (1), `and_india` (1) |
| 5. Women's ethnic kurtas ≤₹1,000 | 200 | 5.1s* | 20 | 20/20 | 11/20 | 20/20 | **0/20** | 4/20 | 13/20 | 0/20 | `ajio` (11), `myntra` (3), `tata_cliq_fashion` (3), `amazon_in` (1), `flipkart` (1) |
| **Totals / Avg** | **5/5** | **3.08s** | **100** | **100%** | **54%** | **100%** | **0% (0/100)** | **22%** | **71%** | **0%** | Same Google Shopping India `ibp=oshop` feed as SerpApi |

*\*Query 1 returned mostly ₹1,499–₹6,760 sweaters (H&M, Only, Mytheresa, DOROSE) because `max_price` was not applied upstream; all 100 items returned `https://www.google.com/search?ibp=oshop&...` links, no `product_description`, no `brand`, and no colour/size variants.*

### API B — Real-Time Amazon Data (`country=IN`, `page=1`)

| Query | HTTP | Time | Domain Returned | Products | ASINs | INR Prices | Direct `amazon.in` URLs | Valid Images | Ratings/Reviews | Delivery/Avail | `has_variations` | Tracking Params |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. Women's oversized beige sweater | 200 | 3.97s | `www.amazon.in` | **48** | 48/48 | 48/48 | **48/48 (100%)** | 48/48 | 36/48 | 48/48 | 37/48 | **0** |
| 2. Women's wide-leg black trousers | 200 | 2.13s | `www.amazon.in` | **48** | 48/48 | 48/48 | **48/48 (100%)** | 48/48 | 47/48 | 48/48 | 43/48 | **0** |
| 3. Women's casual college tops | 200 | 2.44s | `www.amazon.in` | **48** | 48/48 | 48/48 | **48/48 (100%)** | 48/48 | 46/48 | 48/48 | 44/48 | **0** |
| **Totals / Avg** | **3/3** | **2.84s** | **`www.amazon.in`** | **144** | **100%** | **100%** | **100% (144/144)** | **100%** | **89.6%** | **100%** | **86.1%** | **0%** |

- **Amazon India Confirmed Live:** Every single URL was a clean, canonical direct Amazon India product page (`https://www.amazon.in/dp/<ASIN>`), e.g. `https://www.amazon.in/dp/B0CXSSLR76` (`GRECIILOOKS Women High Rise High Waist Trousers Flared Korean Style`, ₹549 vs MRP ₹1,999, `3.7★`, `4,516` ratings, `"500+ bought in past month"`, `"FREE delivery Thu, 24 Dec"`).
- **Fields Not Present on `/search`:** `brand` (embedded in title, not a separate field) and full bullet descriptions/size arrays (available only via a secondary product-details endpoint by ASIN, which costs an extra request per item).

### API C — Real-Time Web Search (`gl=in`, `hl=en`, `num=10`)

| Query | HTTP | Time | Results | Target Domain Hits | Direct Product Pages | Category / Search Pages | Price in Snippet | Product Images |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. `site:myntra.com women's oversized beige sweater` | 200 | 3.14s | 9 | 9/9 | **7** (`/buy`) | 2 | 5/9 | 0/9 |
| 2. `site:ajio.com women's black wide-leg trousers` | 200 | 2.99s | 9 | 8/9 | **5** (`/p/...`) | 4 | 4/9 | 0/9 |
| 3. `site:tatacliq.com women's casual dresses` | 200 | 6.69s | 9 | 8/9 | **2** (`/p-mp...`) | 7 | 3/9 | 0/9 |
| 4. `site:nykaafashion.com women's tops` | 200 | 4.49s | 9 | 9/9 | **3** (`/p/...`) | 6 | 1/9 | 0/9 |
| 5. `site:biba.in women's ethnic kurtas` | 200 | 4.58s | 9 | 7/9* | **0** | 9 | 0/9 | 0/9 |
| 6. `Indian fashion retailers women's college outfits under ₹2,000` | 200 | 3.25s | 9 | N/A | **0** | 9 | 5/9 | 0/9 |
| **Totals / Avg** | **6/6** | **4.19s** | **54** | **41/45** | **17 (31.5%)** | **37 (68.5%)** | **18 (33.3%)** | **0 (0%)** |

*\*2 of the 9 Biba results returned `https://www.google.com/goto?url=...` redirect wrappers instead of direct `biba.in` URLs.*

---

## 5. Side-by-Side Provider Comparison

| Metric | SerpApi Google Shopping *(Existing Primary)* | OpenWeb Ninja Product Search v2 *(API A)* | OpenWeb Ninja Amazon Data *(API B)* | OpenWeb Ninja Web Search *(API C)* |
|---|---|---|---|---|
| **Auth Status** | Verified `200 OK` | Verified `200 OK` | Verified `200 OK` | Verified `200 OK` |
| **Free-Plan Allowance** | `250 req/month` *(verified via `/account.json`)* | `100 req/month` *(published; dashboard check needed)* | `100 req/month` *(published; check `country=IN` credit weight)* | `100 req/month` *(published)* |
| **Items per Call** | **40** | 20 | **48** | 9 |
| **Avg Response Time** | `2.13s` broad / `1.4–9.0s` targeted | `3.08s` | **`2.84s`** | `4.19s` |
| **Error Rate (Bench)** | Low (occasional 20s render timeout under high concurrency) | `0%` (5/5) | `0%` (3/3) | `0%` (6/6) |
| **Product Relevance** | High (`88–100%` across curated retailers) | High (same Google Shopping index) | **High** (native Amazon India search) | Low for catalog (`68.5%` category pages) |
| **Valid Product Images** | **100%** | **100%** | **100%** | **0%** (text snippets only) |
| **INR Prices** | **100%** | **100%** | **100%** (+ original MRP) | `33.3%` (unstructured snippet regex) |
| **Direct Merchant URLs** | **0%** (Google `ibp=oshop` offer links) | **0%** (identical Google `ibp=oshop` links) | **100%** (`amazon.in/dp/<ASIN>`) | `31.5%` product pages (`68.5%` category pages) |
| **Retailer Coverage** | **15/16 benchmarked Indian retailers** | Same Google Shopping India retailers (smaller page size: 20) | **Amazon India only (`www.amazon.in`)** | Any indexed domain (`site:` queries) |
| **Data Richness** | Title, price, MRP, rating, reviews, delivery, source, thumbnail | Title, price, on_sale, rating (22%), shipping (71%), store_name, photo | **Richest:** ASIN, price+MRP, rating/reviews (90%), delivery (100%), `has_variations` (86%), `sales_volume`, Prime/Best-Seller/Coupon | Title, URL, text snippet only |
| **Unique Contribution vs. SerpApi** | Baseline (`171` unique items in saved Stage 1 pool) | **Low** — `47.4%` exact duplicates; `0` direct URLs; `0` new retailers | **Very High** — **`91.6%` unique (`120` items)** + **`127` direct `amazon.in` URLs** | `16` direct Myntra/AJIO/Tata CLiQ/Nykaa URLs, but **no images** |

---

## 6. Product Overlap & Duplicate Analysis

Compared against our saved SerpApi Google Shopping India baseline pool (`171` deduplicated items from `stage1_broad.json` + `benchmark_results.json` samples) using ASIN matching, normalized URL matching, and brand/title Jaccard similarity + retailer + price proximity:

| Comparison | Raw Items | Internal Dupes | Internal Unique | Exact Duplicate | Same Product, Diff Retailer | Similar Product | Uncertain Match | Strictly Unique | Duplicate % | Direct-URL Unique Contributions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **API A (Product Search v2) vs. SerpApi** | 100 | 22 | 78 | **37** | 0 | 4 | 0 | 37 | **47.4%** | **0** |
| **API B (Amazon Data) vs. SerpApi** | 144 | 13 | 131 | **4** | 0 | 7 | 0 | **120** | **3.1%** | **127** |
| **API B vs. SerpApi + API A** | 144 | 13 | 131 | **4** | 0 | 8 | 0 | **119** | **3.1%** | **127** |
| **API C (Web Search Product Pages) vs. Combined** | 17 | 1 | 16 | 0 | 0 | 0 | 0 | **16** | **0.0%** | **16** *(no images)* |

### Critical Findings on Overlap
1. **API A is a mirror of SerpApi's Google Shopping feed:** On the two queries with identical phrasing (`Women's casual dresses` and `Women's ethnic kurtas`), API A returned the **exact same top-20 merchants and products** as SerpApi (e.g., `Janasya Geometric Print Straight Kurta For Women ₹431`, `Bollyclues Women's Cotton Printed Midi Dress ₹410`, `AND`, `Pantaloons`, `Global Desi`, `AJIO.com`, `Tata CLiQ Fashion`). Running API A alongside SerpApi wastes credits on duplicates.
2. **API B unlocks a genuinely distinct Amazon India catalog:** SerpApi Google Shopping only surfaces a fraction of Amazon India's inventory (and without ASINs or direct URLs). API B returned **120 strictly unique Amazon India items (`91.6%`)** with `48` items/call, verified ASINs, and `100%` direct `amazon.in/dp/<ASIN>` URLs!
3. **API C finds direct URLs for Myntra & AJIO, not complete product cards:** `16` unique direct product URLs (`Myntra` 7, `AJIO` 5, `Nykaa` 3, `Tata CLiQ` 2 before dedupe), **0** product images, and unreliable snippet pricing — useful only for lazy link lookup, never as a product grid feed.

---

## 7. Direct Merchant URL Analysis

| Provider | Direct Merchant Product URLs | Link Format Observed |
|---|---|---|
| **SerpApi Google Shopping** | `0%` | `https://www.google.com/search?ibp=oshop&q=...` |
| **OpenWeb Ninja Product Search v2 (API A)** | `0%` | `https://www.google.com/search?ibp=oshop&q=...&gl=in&hl=en` |
| **OpenWeb Ninja Amazon Data (API B)** | **`100%` (144/144)** | `https://www.amazon.in/dp/<ASIN>` (clean, zero affiliate/tracking params) |
| **OpenWeb Ninja Web Search (API C)** | `31.5%` (17/54) product pages | Direct `/buy` (Myntra), `/p/` (AJIO, Nykaa), `/p-mp` (Tata CLiQ); `68.5%` category pages + occasional `google.com/goto` |

---

## 8. Indian Retailer Coverage Summary

- **SerpApi Google Shopping:** Verified coverage across **15/16** benchmarked Indian fashion retailers (`Strong`: Amazon India, Meesho, Myntra, AJIO, Tata CLiQ Fashion, Savana, Nykaa Fashion, Westside, Flipkart, Biba, Decathlon, Libas, H&M India; `Moderate`: Bewakoof, Max Fashion; `Weak`: AND).
- **OpenWeb Ninja Product Search v2 (API A):** Detected `amazon_in`, `myntra`, `ajio`, `tata_cliq_fashion`, `hm_india`, `meesho`, `flipkart`, `and_india` organically — identical Indian retailer footprint to SerpApi broad queries, with half as many items per call (20 vs. 40).
- **OpenWeb Ninja Amazon Data (API B):** **100% Amazon India (`www.amazon.in`)** — far deeper and richer than SerpApi for Amazon India specifically.
- **OpenWeb Ninja Web Search (API C):** Reliable `site:` product-page recovery for **Myntra** (`7/9`) and **AJIO** (`5/9`), weak for **Tata CLiQ** (`2/9`) and **Nykaa Fashion** (`3/9`), and ineffective for **Biba** (`0/9`) and broad non-`site:` queries (`0/9`).

---

## 9. Performance & Cost Comparison

| Provider | Published Free Plan | Published Paid Entry | Items / Req | Avg Latency | Effective Cost-Efficiency Notes |
|---|---|---|---:|---:|---|
| **SerpApi** | `250 req/mo` *(verified live)* | `$75/mo` (5,000 searches = `$0.015/req` — verify current plan page) | 40 | `2.1–5.0s` | Best multi-retailer breadth per call (covers 11+ Indian retailers in broad+targeted mode) |
| **OpenWeb Ninja Product Search v2** | `100 req/mo` (`1 req/s`) | ~$25/mo tier *(exact v2 tier unverified in live dashboard)* | 20 | `3.08s` | Half the items/call of SerpApi on the same Google Shopping feed → **backup only** |
| **OpenWeb Ninja Amazon Data** | `100 req/mo` (`1 req/s`) | ~$25/mo (~10k reqs; check `country=IN` credit weight in dashboard) | **48** | **`2.84s`** | **Best value for Amazon India:** 48 direct `amazon.in/dp/...` listings in 1 request |
| **OpenWeb Ninja Web Search** | `100 req/mo` (`1 req/s`) | `$25/mo` (10k reqs) / `$0.005` PAYG | 9 (`~2.8` product pages) | `4.19s` | Poor ROI for catalog search (no images, mostly category pages); only viable for rare on-demand URL lookup |

*(Unverified pricing details are explicitly marked above; verify exact per-API credit weights inside your OpenWeb Ninja dashboard before scaling to paid tiers.)*

---

## 10. Recommended Provider Architecture

### Verdict: **Option B (with Conditional Routing) — `SerpApi Primary (Multi-Retailer) + OpenWeb Ninja Amazon Data (Amazon India Direct Provider) + OpenWeb Ninja Product Search v2 (Failover Backup Only)`**

Answering the core decision question:
> **Which combination of providers gives our AI Fashion Stylist the best product coverage, direct retailer links, reliable Indian fashion results and backup capability at the lowest practical API cost, while minimising duplicate searches and wasted credits?**

**The optimal combination is:**
1. **Primary Multi-Retailer Engine → SerpApi Google Shopping India (`gl=in`, `hl=en`)**
   - Handles **Westside, Meesho, Max Fashion, Savana** + the Phase 2 expansion retailers (**Myntra, AJIO, Tata CLiQ Fashion, Nykaa Fashion, Flipkart, Biba / H&M India**).
   - Uses broad-first + selective targeted calls with 15-minute TTL caching so 1 broad call already populates Amazon/Myntra/AJIO/Tata CLiQ/Flipkart.
2. **Dedicated Amazon India Direct Provider → OpenWeb Ninja Real-Time Amazon Data (`country=IN`)**
   - Replaces SerpApi for **Amazon India** when Amazon India is requested (or enriches Amazon India searches with `48` direct `https://www.amazon.in/dp/<ASIN>` listings, real MRP discounts, ratings/reviews, `sales_volume`, delivery dates, and `has_variations` in **1 single API call**!).
   - Also eliminates the need to spend SerpApi credits on targeted Amazon India calls, while giving us immediate direct Amazon India links until official **Amazon Creators API** eligibility is active (at which point `AmazonCreatorsProvider` can drop straight into the same `BaseProductSearchProvider` slot).
3. **Conditional Failover Backup Only → OpenWeb Ninja Real-Time Product Search v2 (`country=in`, `language=en`)**
   - **NEVER executed in parallel with SerpApi on healthy requests** (avoids `47.4%` duplicate waste on the exact same Google Shopping feed).
   - Triggered **automatically only** when SerpApi returns HTTP `429` (quota exhausted), `5xx`, or times out — giving true zero-downtime resilience on free/starter quotas!
4. **Deferred / Do Not Run in Main Search → OpenWeb Ninja Real-Time Web Search (API C)**
   - **Do NOT integrate into the search loop** (`0%` product images, `68.5%` category pages, slow `4.19s` latency).
   - Optionally revisit in Phase 3/4 strictly as a **lazy, click-triggered "Find Direct Store Link" helper** for Myntra/AJIO product detail modals (cached 24h by product title+retailer), or pair with approved Indian affiliate feeds (Cuelinks / Admitad) for cleaner direct links.

### Conditional Routing Flow (Zero Wasted Credits)
```mermaid
flowchart TD
    Q["User Search + Filters"] --> Cache{"Query TTL Cache Hit?"}
    Cache -->|Yes| Out["Return Cached Ranked Results (0 credits)"]
    Cache -->|No| Route{"Requested Retailers?"}

    Route -->|Includes Amazon India| Amz["OpenWeb Ninja Amazon Data<br/>(country=IN, 1 call -> 48 direct amazon.in/dp URLs)"]
    Route -->|Includes Non-Amazon Retailers| Serp["SerpApi Google Shopping IN<br/>(Broad-first + Selective Targeted)"]

    Serp -->|HTTP 429 / 5xx / Timeout| Backup["Conditional Failover:<br/>OpenWeb Ninja Product Search v2<br/>(country=in, ONLY on SerpApi failure)"]
    Serp -->|HTTP 200 OK| Merge["Canonical Normalization +<br/>ASIN / URL / Title Deduplication"]
    Backup --> Merge
    Amz --> Merge

    Merge --> Rank["Profile-Aware Ranking Engine"] --> Store["Cache Result + Return JSON"]
```

---

## 11. Summary: What to Integrate vs. Defer

| API | Decision | Role |
|---|---|---|
| **SerpApi Google Shopping** | **Keep as Primary** | Multi-retailer Indian fashion discovery (40 items/call, 15/16 retailers) |
| **OpenWeb Ninja Real-Time Amazon Data** | **Integrate in Phase 2** | Dedicated Amazon India provider (`48` items/call, `100%` direct `amazon.in/dp/<ASIN>` links, `91.6%` unique vs SerpApi, rich ratings/MRP/delivery/variants) |
| **OpenWeb Ninja Real-Time Product Search v2** | **Integrate as Failover Only** | Conditional backup activated strictly on SerpApi 429/5xx/timeout (never parallel with SerpApi) |
| **OpenWeb Ninja Real-Time Web Search** | **Defer** | Do not use for search results (`0%` images, `68.5%` category pages); optional future lazy direct-link lookup for Myntra/AJIO only |

---

## 12. Suggested Next Implementation Steps (Phase 2 — Awaiting Approval)

1. Expand canonical retailer registry from 5 to **11 supported Indian retailers** (keeping all 5 existing + adding top 6 verified: **Myntra, AJIO, Tata CLiQ Fashion, Nykaa Fashion, Flipkart, Biba** — plus optional **H&M India**).
2. Implement `OpenWebNinjaAmazonProvider` (`backend/shopping/providers/openwebninja_amazon_provider.py`) using `BaseProductSearchProvider` for direct `amazon.in` product search, ASIN extraction, MRP discount display, and delivery/rating metadata.
3. Implement `OpenWebNinjaProductSearchProvider` (`backend/shopping/providers/openwebninja_product_provider.py`) wired strictly as a **conditional failover** behind `SerpApiShoppingProvider` inside a `HybridMultiProviderRouter` with per-provider health checks, rate-limit guards (`1 req/s` semaphore for OpenWeb Ninja), and cross-provider deduplication (ASIN + normalized URL + title/retailer/price).
4. Add Supabase migration for persistent `shopping_wishlists` and `shopping_search_history` (with RLS) and update `ShoppingPage.tsx` with the expanded retailer chips, discount/MRP badges, direct `"Buy on Amazon India"` CTAs, and saved wishlists.
