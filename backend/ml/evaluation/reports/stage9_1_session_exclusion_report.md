# Stage 9.1 — Session Exclusion Hardening & Final Acceptance Report

**Date (UTC):** 2026-12-23  
**Active Configuration (Preserved):** `ML_OUTFIT_INTELLIGENCE_V2_ENABLED=true`; Models 1, 2, 2-Projection-Head, and 3 remain strictly `false` (`loaded: false`, Model 3 `PROMOTION_BLOCKED`).

---

## 1. Root-Cause Diagnosis Across the Complete Data Flow

Full end-to-end tracing (`Frontend feedback action -> /api/match/feedback -> MatchFeedbackStore -> /api/match/recommend -> HybridShoppingRouter -> deduplication -> passes_hard_constraints -> complete outfit assembly`) identified four concrete exclusion gaps (in addition to ambiguous wording in the prior Stage 9 UAT summary where "0/3 appeared" had not tested exact same-query re-retrieval):

1. **Cross-provider product ID mismatch:** `passes_hard_constraints` only checked exact `product.id in excluded_product_ids`. If a user rejected an item returned as `amz_in_<ASIN>` (Amazon Data) and a later search returned the same physical product via SerpApi (`serp_amazon_in_<hash>`) or via a deduplication merge (`primary` absorbing `secondary` without recording `merged_product_ids`), the product could bypass exact-ID exclusion.
2. **Missing user isolation & 200-record cap in `MatchFeedbackStore.get_session_exclusions`:** Exclusions did not filter by `user_id` alongside `session_id`, were capped at the latest 200 records, and did not store or query canonical identity keys (`asin`, `normalized_url`, `merged_product_ids`, `retailer_id + normalized_title`).
3. **Frontend customisation & race condition:** `MatchOutfitPage.tsx` previously stored rejected IDs only inside `seenProductIds` (which was cleared on `"Update & Regenerate Matches"` and only updated after the async feedback POST resolved), allowing rapid clicks or customisations to drop client-side rejected IDs.
4. **Incomplete prior UAT proof:** The previous UAT only tested `Show Alternatives` with a color-rotated query (`offset=1`) and had not verified exact same-query re-retrieval (`"Update & Regenerate Matches"`), repeated alternatives (`offset=1, 2`), cross-provider canonical ID re-indexing, or fresh-session re-eligibility.

---

## 2. Corrections Implemented

- [deduplication.py](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/backend/shopping/deduplication.py) — Preserves `raw_attributes["merged_product_ids"]` whenever two provider records merge into one canonical product.
- [feedback_store.py](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/backend/matching/feedback_store.py) — Stores canonical identity fields (`asin`, `normalized_url`, `merged_product_ids`, `canonical_keys`) inside `feature_snapshot`; scopes `get_session_exclusions(session_id, user_id=...)` strictly by `(session_id, user_id)` without a 200-record cap; adds `get_session_exclusion_keys(session_id, user_id=...)`.
- [compatibility_engine.py](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/backend/matching/compatibility_engine.py) — Adds `extract_canonical_product_keys(product)` (`id`, `merged_product_ids`, `asin`, non-Google `normalized_url`, `retailer_id + normalized_title`); updates `passes_hard_constraints` and `rank_matching_candidates` to filter both exact IDs and canonical keys BEFORE ranking while preserving all budget, stock, URL, category, colour, and comfort hard constraints.
- [service.py](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/backend/matching/service.py) — Scopes session exclusions to `(active_session_id, session_user_id)`, expands cached canonical keys for all served products, enforces exclusions before both individual ranking and 3-look complete outfit assembly (`recommended_outfits` & `whole_outfit_evaluation`), and logs `session_exclusions_active_count` and `candidates_excluded_count` in `ai_metadata`.
- [MatchOutfitPage.tsx](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/frontend-v2/src/pages/MatchOutfitPage.tsx) — Tracks `rejectedProductIds` separately from `seenProductIds`, updates immediately on negative feedback click (no race condition), preserves rejected IDs across both `"Show Alternatives"` and `"Update & Regenerate Matches"` within the same session, and resets only when starting a new anchor garment.
- [test_stage9_session_exclusions.py](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/backend/test_stage9_session_exclusions.py) — 6 end-to-end tests covering all 8 required Stage 9.1 test cases on real product snapshots.

---

## 3. Verification Results

### Automated Backend Tests & Frontend Build
| Check | Result | Details |
| :--- | :---: | :--- |
| `backend.test_stage9_session_exclusions` | **6/6 PASSED** | Dislike, reject with & without reason, multi-category reject, repeated alternatives wrap-around (`offset=1..4`), cross-provider ASIN/URL canonical exclusion, fresh session & unrelated user isolation |
| `backend.test_stage9_real_world` | **6/6 PASSED** | Real-product scoring, saree rules, Western dress potli guard, multi-outfit + snapshots, v1 fallback |
| `backend.test_match_my_outfit` | **10/10 PASSED** | Full Match My Outfit regression suite |
| `backend.test_stage7_integration` | **4/4 PASSED** | V2 default, rollback, crash fallbacks, secret/path-safe capabilities |
| `backend.test_shopping_studio` | **29/29 PASSED** | Shopping Studio & multi-provider router completely intact |
| `frontend-v2` (`npm run build`) | **PASSED** | `tsc -b && vite build` clean in `1.25s` (`0` errors) |

### Live Chrome UI Exclusion Acceptance Test (`http://127.0.0.1:5173/match-outfit` + `http://127.0.0.1:5000`)
- **Session 1 (`match-6adcec7a7e`):** Generated `18` live products and `3` curated outfits for *Burgundy Sculpted Midi Dress* (`under ₹3,000`).
- **3 Negative Feedback Actions Submitted via UI:**
  1. `dislike` on `amz_in_B0HR5T6VZY` (`reason_note: null`)
  2. `reject_recommendation` on `amz_in_B0HKGQFSN4` (`reason_note: "Wrong colour"`)
  3. `reject_recommendation` on `amz_in_B0HM2FYFLX` (`reason_note: null`)
  - Canonical keys captured in persistent store: **`3/3`**.
- **Click `"Update & Regenerate Matches"` (Exact Same Query & Cached Pool, `offset=0`):**
  - Session preserved: **`True`** (`match-6adcec7a7e`)
  - Excluded products filtered successfully: **`3/3`** (`actively_filtered_count: 3`)
  - Reappeared in product cards: **`0`** | Reappeared in any of the 3 curated outfits: **`0`**
- **Repeated `"Show Alternatives"` Clicks:**
  - Click #1 (`offset=1`): **`3/3`** excluded (`actively_filtered_count: 7`), `0` leaked in cards or outfits.
  - Click #2 (`offset=2`): **`3/3`** excluded (`actively_filtered_count: 14`), `0` leaked in cards or outfits.
- **Fresh Session (`match-23d5a46c76`, page reload + same dress/prompt):**
  - Distinct session ID: **`True`**
  - Session 1 excluded products eligible again in fresh Session 2: **`3/3`**
- **Production Feedback Store Hygiene:** UAT probe `feedback.json` removed after verification (`production_feedback_cleaned: true`, `total_feedback: 0`). Genuine user feedback count remains honestly `0`.

---

## Verdict
**PASS — Stage 9.1 complete.** Awaiting approval before proceeding to Stage 10.
