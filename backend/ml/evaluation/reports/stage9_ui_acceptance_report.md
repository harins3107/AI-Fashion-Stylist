# Stage 9 — Final User Interface Acceptance Test Report

**Date (UTC):** 2026-12-23  
**Test Environment:** Live FastAPI backend (`http://127.0.0.1:5000`) + Live Vite React frontend (`http://127.0.0.1:5173/match-outfit`), driven end-to-end in headless Google Chrome (CDP) against live `HybridShoppingRouter` (`Amazon India + Google Shopping India`).  
**Production Feature Flags:** `ML_OUTFIT_INTELLIGENCE_V2_ENABLED=true`; Models 1, 2, 2-Projection-Head, and 3 remain strictly `false` (`loaded: false`, Model 3 `PROMOTION_BLOCKED`).  
**Code Modifications Made During UAT:** None (existing Stage 9 implementation passed all acceptance checks cleanly).

---

## 1. Complete Outfit Recommendations (Live Real Shopping Products in UI)

All three domain scenarios were executed through the actual `/match-outfit` frontend (Digital Wardrobe anchor selection -> `/api/match/analyze-garment` -> prompt submission -> `/api/match/recommend` -> live DOM verification):

| Domain | Anchor Garment & Prompt | Live Products Returned | Curated Outfits Rendered | Top Look Score & Est. Total | Retailers | Hard Violations | Browser Console Errors |
| :--- | :--- | :---: | :---: | :---: | :--- | :---: | :---: |
| **Western** | *Burgundy Sculpted Midi Dress* — blazer, block heels, structured bag under ₹3,000 | **15** (`6` outerwear, `6` footwear, `3` bags) | **3 / 3** | **88.8%** (₹1,552) | Amazon India (12), Meesho (3) | **0** | **0** |
| **Indo-Western Fusion** | *Indigo Handblock Cotton Straight Kurta* — tailored trousers, structured blazer, oxidized silver jhumkas under ₹3,000 | **18** (`6` bottoms, `6` outerwear, `6` jewellery) | **3 / 3** | **78.5%** (₹2,182) | Amazon India (18) | **0** | **0** |
| **Indian Ethnic** | *Sage Green Embroidered Chanderi Kurta* — palazzos, dupatta, comfortable flat juttis (`no high heels`), jhumkas under ₹2,000 | **24** (`6` bottoms, `6` dupatta, `6` footwear, `6` jewellery) | **3 / 3** | **91.4%** (₹1,487.10) | Amazon India (24) | **0** | **0** |

**Verified Product & Rendering Details (`57/57` live products across all 3 runs):**
- **URLs:** `57/57` valid `https://` retailer links rendered (`View Product` anchors match API payload).
- **Prices:** `57/57` real INR prices, all strictly within budget caps.
- **Retailer Names:** `57/57` real merchant badges rendered (`Amazon India`, `Meesho`).
- **Images:** `57/57` real HTTPS `image_url` values; all visible above-the-fold thumbnails loaded cleanly (`naturalWidth > 0`, while below-the-fold images are intentionally deferred via `<img loading="lazy" />`).
- **Scores & Explanations:** `57/57` compatibility scores (`% Match`) and `"Why it matches:"` rationales rendered; clicking `"View compatibility breakdown"` expanded the full breakdown panel (`Colour Harmony`, `Occasion`, etc.) cleanly; all 3 curated outfit cards rendered with `Choose Look` and `Save` actions.

---

## 2. Feedback Workflow (Executed Through Actual Frontend UI)

All 7 actions were triggered via real DOM clicks on the active Indian Ethnic session (`match-630e6bd981`):

| UI Action | API `feedback_type` | HTTP | UI State Verified | Reason Preserved | `feature_snapshot` | `outfit_snapshot` |
| :--- | :--- | :---: | :--- | :--- | :---: | :---: |
| **Choose Preferred Outfit** (Option 2) | `choose_preferred_outfit` | `200` | Marked `"Preferred Look"` | `null` | Yes | Yes (`complete_outfit_2`) |
| **Save Outfit** (Option 1) | `save_outfit` | `200` | Marked `"Saved"` | `null` | Yes | Yes (`complete_outfit_1`) |
| **Like** (Card #1) | `like` | `200` | Active highlight | `null` | Yes | N/A |
| **Dislike** (Card #2) | `dislike` | `200` | Active highlight | `null` | Yes | N/A |
| **Reject with reason** (Card #3) | `reject_recommendation` | `200` | Inline chip `"Wrong colour"` -> Submit | `"Wrong colour"` | Yes | N/A |
| **Reject without reason** (Card #4) | `reject_recommendation` | `200` | Blank input -> Submit | `null` | Yes | N/A |
| **Request Alternatives** | `request_alternatives` | `200` | `"Show Alternatives"` triggered reload | `null` | Yes | Yes (`complete_outfit_1`) |

---

## 3. Persistence Across Backend Restart & Production Store Hygiene

1. **Before Restart:** Confirmed all 7 records written to persistent production storage at [feedback.json](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/backend/output/matching/feedback.json) with complete `feature_snapshot` (`7/7`) and `outfit_snapshot` (`3/3` outfit actions, including full `recommended_combination` pieces, scores, and prices).
2. **Backend Restart:** Terminated FastAPI server (`port 5000`), verified port `5000` had zero listening processes, and started a fresh FastAPI uvicorn process (`PID 21992`).
3. **After Restart:** Queried both `http://127.0.0.1:5000/api/match/feedback?session_id=match-630e6bd981` and Vite proxy `http://127.0.0.1:5173/api/match/feedback?session_id=match-630e6bd981` — **all `7/7` records persisted identically** (`trainable_with_feature_snapshot: 7`, `with_outfit_snapshot: 3`), and `/api/match/capabilities` dynamically reflected those 7 stored events while keeping Model 3 `PROMOTION_BLOCKED`.
4. **Post-UAT Cleanup & Test Isolation:** Removed the UAT probe `feedback.json` after restart verification (`total_feedback: 0`), then ran the automated backend test suites and confirmed `backend/output/matching/feedback.json` remained absent (`PROD_FEEDBACK_EXISTS: False`). **Zero fabricated or automated test feedback remains in the production feedback store; genuine user feedback count is honestly `0`.**

---

## 4. Session Behaviour

- **Same Session Preserved:** `Show Alternatives` remained in session `match-630e6bd981` and incremented `alternatives_offset` from `0` to `1`.
- **Rejected & Disliked Product Exclusions:** `0/3` excluded products (`amz_in_B0HSXDBSJ6`, `amz_in_B0HCW2JRWB`, `amz_in_B0GJLBRSDF`) reappeared in the subsequent recommendations.
- **Alternative Diversity:** `24/24` newly returned alternative products were genuinely different from the previous round's 24 products.
- **Saved & Preferred Outfits:** `complete_outfit_1` (saved) and `complete_outfit_2` (preferred) were clearly identified both in the UI state (`Saved` / `Preferred Look`) and in the persisted feedback records (`outfit_id`, `selected_product_ids`, `outfit_snapshot`).

---

## 5. Regression, Reliability & Build Verification

- **Feature Flags Confirmed Live (`/api/match/capabilities`):** `outfit_intelligence_v2_enabled: true` (`active_engine: "outfit_intelligence_v2"`, `fallback_engine: "baseline_7dim_v1"`), `model1_detector_enabled: false` (`loaded: false`), `model2_visual_matcher_enabled: false` (`loaded: false`), `model2_projection_head_enabled: false`, `model3_ranker_enabled: false` (`PROMOTION_BLOCKED`).
- **Focused Backend Tests:**
  - `backend.test_stage9_real_world` + `backend.test_match_my_outfit` + `backend.test_stage7_integration`: **20/20 PASSED** (`0.483s`).
  - `backend.test_shopping_studio`: **29/29 PASSED** (`2.727s`).
- **Frontend Production Build (`frontend-v2`):** `npm run build` (`tsc -b && vite build`) **PASSED** in `1.51s` (`0` errors).
- **Existing Features Live Health:** Shopping Studio UI (`/shopping`) rendered cleanly in Chrome; `/api/shopping/config`, `/api/try-on/presets`, `/api/try-on/looks`, and `/api/ai/status` all returned `HTTP 200 OK`.

---

## Acceptance Verdict

**PASS — Ready for Stage 10 approval.** All UI recommendation, feedback, persistence, session-exclusion, hard-constraint, and regression criteria passed on the live application with zero code rewrites and zero test data left in the production feedback store.
