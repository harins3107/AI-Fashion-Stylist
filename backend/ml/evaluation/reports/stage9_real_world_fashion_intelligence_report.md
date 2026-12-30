# Stage 9 Report — Real-World Fashion Intelligence & Recommendation Quality

**Date (UTC):** 2026-12-23  
**Active Configuration (Stage 8 Preserved):** `ML_OUTFIT_INTELLIGENCE_V2_ENABLED=true`; `ML_MODEL1_DETECTOR_ENABLED=false`, `ML_MODEL2_VISUAL_MATCHER_ENABLED=false`, `ML_MODEL2_PROJECTION_HEAD_ENABLED=false`, `ML_MODEL3_RANKER_ENABLED=false`; automatic fallback to `baseline_7dim_v1` preserved; root `.env` untouched.  
**Real Product Snapshot:** [stage9_real_products_snapshot.json](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/backend/ml/evaluation/reports/stage9_real_products_snapshot.json) (`156` genuine live listings across `4` retailers)  
**Before / After Raw Metrics:** [stage9_real_world_eval_pre.json](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/backend/ml/evaluation/reports/stage9_real_world_eval_pre.json) vs [stage9_real_world_eval_post.json](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/backend/ml/evaluation/reports/stage9_real_world_eval_post.json)

---

## 1. Recovered Stage 9 Work

- Confirmed Stage 8 completion via [stage8_v2_activation_readiness_report.md](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/backend/ml/evaluation/reports/stage8_v2_activation_readiness_report.md) and live feature-flag checks.
- Recovered the single pre-interruption Stage 9 file: [fetch_stage9_real_products.py](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/backend/ml/evaluation/fetch_stage9_real_products.py).
- Fixed its `ShoppingFilter` constructor argument (`max_results` -> `limit`), expanded coverage with Western structured sling bags and ivory cotton shirts (`13` total real queries), and executed it against the live `HybridShoppingRouter` (`SerpApi Google Shopping India + OpenWeb Ninja Amazon India`) to capture `156` genuine products without fabricating any product, URL, image, price, or availability.

---

## 2. Files Created & Modified

### Created
- [evaluate_stage9_real_world.py](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/backend/ml/evaluation/evaluate_stage9_real_world.py) — Deterministic before-vs-after real-product evaluation harness across 8 scenarios (all 5 combination families + Western, Indian ethnic, Indo-Western, and hard-constraint stress test) and 4 real-product discrimination benchmarks.
- [test_stage9_real_world.py](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/backend/test_stage9_real_world.py) — 6 automated Stage 9 unit & FastAPI integration tests using the real product snapshot and isolated temporary feedback stores.
- [stage9_real_products_snapshot.json](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/backend/ml/evaluation/reports/stage9_real_products_snapshot.json) — 156 genuine live retailer listings (`Amazon India: 85`, `Meesho: 50`, `Westside: 19`, `Savana: 2`).
- [stage9_real_world_eval_pre.json](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/backend/ml/evaluation/reports/stage9_real_world_eval_pre.json) & [stage9_real_world_eval_post.json](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/backend/ml/evaluation/reports/stage9_real_world_eval_post.json) — Pre- and post-improvement quantitative telemetry on the exact same real catalog.
- [stage9_real_world_fashion_intelligence_report.md](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/backend/ml/evaluation/reports/stage9_real_world_fashion_intelligence_report.md) — This report.

### Modified
- [fetch_stage9_real_products.py](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/backend/ml/evaluation/fetch_stage9_real_products.py) — Fixed `ShoppingFilter(limit=12)` and added Western bag/top queries.
- [outfit_intelligence.py](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/backend/ml/compatibility/outfit_intelligence.py) — Pre-compiled single-pass real-product attribute extractor (`extract_real_product_attributes`), real-title formality calibration (handling multi-keyword Indian SEO titles, oxidized silver vs bridal kundan, saree blouses, block heels, palazzos), non-fusion Western-vs-Indian ceremonial accessory guard, whole-outfit saree+dupatta structural guard, explicit `pattern_coordination_score` and `footwear_accessory_score`, and brand/title-token MMR diversity reranking.
- [compatibility_engine.py](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/backend/matching/compatibility_engine.py) — Enriched `product_to_outfit_piece` with honest extracted real attributes, added authentic bag/blouse category tokens without weakening hard constraints, tightened non-fusion Western-vs-ethnic style scoring, and passed title/brand to MMR.
- [intent_interpreter.py](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/backend/matching/intent_interpreter.py) — Fixed complete-outfit category inference so sarees never request a redundant dupatta (`tops`, `footwear`, `bags`, `jewellery`), while kurtas, lehengas, dresses, tops, and bottoms map to their authentic companions.
- [retriever.py](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/backend/matching/retriever.py) — Context-aware queries for saree blouses (`silk saree blouse readymade`), dress outerwear (`structured blazer jacket`), and Indo-Western fusion queries.
- [models.py](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/backend/matching/models.py), [service.py](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/backend/matching/service.py), [feedback_store.py](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/backend/matching/feedback_store.py), [matching.py (schemas)](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/backend/schemas/matching.py), [matching.py (API)](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/backend/api/matching.py) — Multi-option complete outfit assembly (`recommended_outfits`, up to 3 diverse looks while preserving `whole_outfit_evaluation`), session outfit-snapshot caching, and full structured feedback (`like`, `dislike`, `save_outfit`, `choose_preferred_outfit`, `request_alternatives`, `reject_recommendation` with optional reason, plus legacy types).
- [matching.ts](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/frontend-v2/src/types/matching.ts), [matchingService.ts](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/frontend-v2/src/services/matchingService.ts), [MatchOutfitPage.tsx](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/frontend-v2/src/pages/MatchOutfitPage.tsx) — Curated Complete Outfit Options selector (`Choose Look`, `Save`), inline `Reject` with optional reason chips/input, and automatic `request_alternatives` feedback logging.

---

## 3. Real Product Acquisition & Before-vs-After Compatibility Evaluation

All evaluations ran on the exact same `156` live shopping listings (`Amazon India: 85`, `Meesho: 50`, `Westside: 19`, `Savana: 2`, `100%` real prices & URLs).

### Real-World Attribute Extraction Coverage (No Fabricated Attributes)
| Signal | Pre-Stage 9 | Post-Stage 9 | Delta |
| :--- | :---: | :---: | :---: |
| Colour Extracted from Listing | `42.3%` | **`56.4%`** | **`+14.1%`** |
| Fabric / Material Extracted | `33.3%` | **`41.7%`** | **`+8.4%`** |
| Silhouette / Fit Extracted | `18.6%` | **`25.6%`** | **`+7.0%`** |
| Average Outfit Confidence | `0.54` | **`0.76`** | **`+0.22`** |

### Real-Product Outfit Discrimination Benchmarks (Cohesive vs Mismatched Real Outfits)
| Benchmark (100% Real Snapshot Listings) | Pre Margin | Post Good vs Bad | Post Margin | Result |
| :--- | :---: | :---: | :---: | :---: |
| Saree + Gold Blouse + Jutti + Potli + Kundan vs Shirt + Sneakers + Sling + Oxidized | `+9.70` (FAIL) | `83.13` vs `46.16` | **`+36.97`** | **PASS** |
| Emerald Midi Dress + Blazer + Block Heels + Sling vs Sneakers + Wedding Potli | `-0.44` (FAIL) | `73.54` vs `57.33` | **`+16.21`** | **PASS** |
| Kurta Gold Metallic Continuity vs Mixed Gold + Oxidized Silver | `+5.91` (PASS) | `84.59` vs `72.10` | **`+12.49`** | **PASS** |
| Banarasi Saree + Readymade Blouse vs Saree + Redundant Dupatta | `-1.16` (FAIL) | `84.32` vs `73.30` | **`+11.02`** | **PASS** |

### 8-Scenario Complete Outfit Evaluation Summary (Post-Stage 9)
| Scenario | Family & Domain | Overall | Compat | Occasion | Conf | Hard Violations |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `S9_01` | Tops & Bottoms (Western Office) | **85.3** | 88.6 | 87.0 | 0.75 | **0** |
| `S9_02` | Dresses & Outerwear (Western Evening) | **84.3** | 86.8 | 87.0 | 0.76 | **0** |
| `S9_03` | Sarees, Blouses & Accessories (Indian Wedding) | **90.1** | 90.6 | 94.0 | 0.76 | **0** |
| `S9_04` | Kurtas, Palazzos & Dupattas (Indian Cultural) | **89.0** | 88.8 | 87.0 | 0.79 | **0** |
| `S9_05` | Footwear, Handbags & Jewellery (Indian Lehenga) | **90.3** | 90.9 | 94.0 | 0.76 | **0** |
| `S9_06` | Indo-Western Fusion (Kurta + Trouser + Blazer + Silver) | **86.3** | 86.2 | 88.4 | 0.71 | **0** |
| `S9_07` | Indo-Western Fusion (Brocade Skirt + Top + Ethnic Acc) | **89.8** | 93.2 | 87.0 | 0.76 | **0** |
| `S9_08` | Hard-Constraint Stress (₹1,200, no black, no high heels, distractors) | **87.5** | 89.8 | 87.0 | 0.75 | **0** |

- **Preference checks:** `20/20` PASSED.
- **Hard constraint violations:** `0` across all 8 scenarios (strict budget, excluded colour, no high heels, valid URL, in-stock, and cross-category distractor rejection verified on real listings).

---

## 4. Feedback Collection Status

- Implemented end-to-end backend + frontend structured feedback for: `like`, `dislike`, `save_outfit`, `choose_preferred_outfit`, `request_alternatives`, `reject_recommendation` (with optional reason), plus backward-compatible `fit_comfort_mismatch` and `color_style_unsuitable`.
- Both product-level `feature_snapshot` (7 dimensions + v2 silhouette/fabric/outfit/confidence signals) and outfit-level `outfit_snapshot` (all pieces, scores, conflicts, total estimated INR price, compared outfit IDs) are cached per session and preserved automatically on feedback submission.
- **Genuine User Feedback Status (Honest Disclosure):** `backend/output/matching/feedback.json` does **not** exist yet (`total_feedback: 0`, `trainable_with_feature_snapshot: 0`, `meets_ltr_minimum_threshold: false`). All automated tests run against isolated temporary directories so zero synthetic/test records pollute production feedback. Model 3 remains strictly `PROMOTION_BLOCKED`.

---

## 5. Verification Results (Tests, Build, Health & Performance)

| Check | Result | Details |
| :--- | :---: | :--- |
| `backend.test_stage9_real_world` | **6/6 PASSED** | Real-product attribute parsing, saree rules, Western dress potli rejection, multi-outfit + feedback snapshots, v1 fallback |
| `backend.test_match_my_outfit` | **10/10 PASSED** | Full Match My Outfit pipeline, hard constraints, Gemini->Ollama failover, feedback backward compatibility |
| `backend.test_stage7_integration` | **4/4 PASSED** | V2 default, instant rollback, crash fallbacks, secret/path-safe capabilities |
| `backend.test_shopping_studio` | **29/29 PASSED** | Multi-provider shopping architecture completely intact |
| `backend.test_fastapi_ai_migration` | **19/19 PASSED** | Gemini/Ollama routing, FastAPI endpoints, Try-On preservation |
| `verify_stage8_activation` | **PASSED** | `13/13` top accuracy, `0` hard violations, `3/3` dim checks, `FallbackOK=True` |
| `frontend-v2` (`npm run build`) | **PASSED** | `tsc -b && vite build` clean in `2.76s` (`0` errors) |
| Application Health (`/health`, `/api/match/capabilities`, `/api/shopping/config`, `/api/ai/status`, `/api/match/feedback`) | **ALL HTTP 200** | `outfit_intelligence_v2` active, Models 1–3 `false`, `gemini-3.5-flash-lite` + `ollama qwen3.5:4b` |

### Performance & Memory (CPU-Only)
- **Stage 9 real-product avg scenario latency:** `65.26 ms` (pre) -> **`45.47 ms`** (post, `-30%` faster via pre-compiled single-pass regexes & piece caching).
- **Stage 9 evaluation process RSS:** **`215.8 MB`** (`+3.4 MB` delta).
- **Full FastAPI app health-probe RSS:** **`252.5 MB`** (`3.93 GB` available RAM; zero heavy ML weights loaded).

---

## 6. Remaining Limitations & Next Recommendations

1. **Genuine User Feedback (`0 / 300`):** Real interactive user feedback still needs to be collected via Match My Outfit before any Model 3 ranker training or evaluation is considered.
2. **Retailer Listing Metadata Sparsity:** ~43% of raw retailer titles still omit explicit colour words and ~58% omit fabric words (relying on product photos). Future opt-in lightweight visual attribute extraction on cached thumbnails (when hardware permits) could lift colour/fabric coverage further without guessing.
3. **SerpApi Per-Retailer Timeouts:** 3 targeted per-retailer calls timed out at 18s during live snapshot acquisition (broad + Amazon India calls still returned 12/12 real items per query).
4. **Recommendation:** Proceed to user testing in the live Match My Outfit UI to gather genuine feedback snapshots before considering Stage 10.
