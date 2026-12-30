# Stage 7 Technical Report — Controlled Integration of Outfit Intelligence v2 and Optional ML Components

**Date (UTC):** 2026-12-23  
**Hardware:** Intel Core Ultra 5 225H (14 logical cores), 23.50 GB RAM, CPU-only (`torch 2.13.0+cpu`, `onnxruntime 1.32.0`, `lightgbm 4.7.0`, `xgboost-cpu 3.2.0`), Windows 11  
**Raw 4-Config E2E JSON:** [stage7_four_config_e2e_results.json](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/backend/ml/evaluation/reports/stage7_four_config_e2e_results.json)  
**Stage 6 Curated Benchmark JSON:** [stage6_outfit_compatibility_eval_seed42.json](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/backend/ml/evaluation/reports/stage6_outfit_compatibility_eval_seed42.json)  
**Production Default Status:** **ALL new ML and V2 feature flags remain OFF by default.** Root `.env` was **not** modified. Model 3 remains strictly disabled (`PROMOTION_BLOCKED`).

---

## 1. Files Created and Modified in Stage 7

### Created
- [backend/test_stage7_integration.py](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/backend/test_stage7_integration.py) — 15 Stage 7 integration tests covering feature flag defaults, secret/path-safe `/api/match/capabilities`, Model 1 lazy load & OpenCV fallback, Model 2 visual cap (`<=25%`) & Indian-ethnic projection-head block, Outfit Intelligence v2 complete-outfit scoring & automatic v1 fallback, hard constraint preservation, Model 3 strict exclusion, and full default-flag rollback parity.
- [backend/ml/evaluation/verify_stage7_e2e.py](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/backend/ml/evaluation/verify_stage7_e2e.py) — Reproducible 4-configuration end-to-end verification harness comparing `Baseline Only`, `V2 Only`, `V2 + Model 1`, and `V2 + Model 1 + Model 2` across Indian ethnic, Western formal/casual, Indo-Western fusion, and sparse-attribute scenarios with real cached weights and cold/warm cache timing.
- [backend/ml/evaluation/reports/stage7_four_config_e2e_results.json](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/backend/ml/evaluation/reports/stage7_four_config_e2e_results.json) — Raw 4-config E2E evaluation telemetry.
- [backend/ml/evaluation/reports/stage7_controlled_integration_report.md](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/backend/ml/evaluation/reports/stage7_controlled_integration_report.md) — This report.

### Modified
- [backend/ml/inference/ml_feature_flags.py](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/backend/ml/inference/ml_feature_flags.py) — Updated `get_ml_models_status()` to expose secret-safe, path-safe capability metadata (active compatibility engine, Model 1/2 availability/loaded/enabled state, EmbeddingCache stats without filesystem paths, Model 2 projection-head cultural restriction, Model 3 `PROMOTION_BLOCKED` status, and fallback availability). All flags default to `False`.
- [backend/matching/models.py](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/backend/matching/models.py) — Added backward-compatible optional fields to `CompatibilityBreakdown` (`silhouette_compatibility`, `fabric_compatibility`, `outfit_compatibility_score`, `occasion_context_score`, `personal_preference_score`, `confidence_score`, `conflict_flags`, `engine_version`) and optional `whole_outfit_evaluation` to `MatchRecommendationResponse`.
- [backend/matching/garment_analyzer.py](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/backend/matching/garment_analyzer.py) — Integrated optional lazy-loaded Model 1 (`get_optional_garment_detector().detect(...)`) for primary-garment bounding-box cropping and multi-garment region counting, with transparent fallback to the existing OpenCV foreground segmentation pipeline. Gemini Vision / Ollama VLM remain the semantic authorities.
- [backend/matching/compatibility_engine.py](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/backend/matching/compatibility_engine.py) — Added `garment_to_outfit_piece()`, `product_to_outfit_piece()`, optional bounded `visual_similarity_map`, and optional `use_outfit_intelligence_v2` relational scoring + MMR diversity inside `rank_matching_candidates()`, with deterministic `passes_hard_constraints()` strictly first and automatic fallback to `baseline_7dim_v1` on any v2 error.
- [backend/matching/service.py](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/backend/matching/service.py) — Added session image byte caching (`_SESSION_IMAGE_CACHE`), `_compute_optional_model2_visual_scores()` (OFF by default, visual weight strictly bounded `<=25%`, projection head blocked on Indian ethnic contexts), `_evaluate_best_complete_outfit_v2()` (multi-category whole-outfit compatibility graph evaluation), and enriched `get_matching_capabilities()` with `ml_capabilities`. Model 3 is strictly absent from the production ranking path.
- [frontend-v2/src/types/matching.ts](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/frontend-v2/src/types/matching.ts) — Added optional TypeScript interfaces for `WholeOutfitEvaluation`, `ml_capabilities`, and extended `CompatibilityBreakdown` fields.
- [frontend-v2/src/pages/MatchOutfitPage.tsx](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/frontend-v2/src/pages/MatchOutfitPage.tsx) — Added a concise, non-intrusive complete-outfit summary banner (overall harmony, colour, silhouette & fabric, occasion, personal fit, accessory impact badge, low-confidence badge, conflict alerts, and stylist tip) and silhouette/fabric/conflict breakdown details inside product cards—without displaying technical model names or cluttering the UI.

### Strictly Untouched
- Root `.env` (not modified).
- `backend/requirements.txt` (not modified).
- Gemini / Ollama `AIModelManager` architecture, Shopping Studio, Digital Wardrobe, Virtual Try-On, and AI Stylist modules.

---

## 2. Integration Architecture

```mermaid
flowchart TD
    REQ["Match My Outfit Request\n(Garment Photo + Styling Request + Optional Profile)"]

    subgraph M1["Optional Model 1 (Flag OFF by default)"]
        DET["yainage90/fashion-object-detection\n(Conditional-DETR-R50, CPU, Lazy + Session LRU)"]
        OCV["Fallback: OpenCV GrabCut / Contour\n(garment_preprocessor.py)"]
        DET -.->|"Disabled / Low-Conf / Low-RAM / Error"| OCV
    end

    REQ --> M1
    M1 -->|"Primary Garment Crop + Multi-Garment Count"| VLM["Gemini Vision (Primary) -> Ollama VLM (Fallback)\nSemantic Authority (Indian Ethnic & Western)"]
    VLM --> GA["GarmentAnalysisResult + StylingSpecification"]
    GA --> SHOP["HybridShoppingRouter\n(SerpApi + OpenWeb Ninja)"]
    SHOP --> HC["Deterministic Hard Constraints (NON-NEGOTIABLE)\nBudget, Availability, Valid URL, Category, Colour/Comfort Exclusions"]

    subgraph M2["Optional Model 2 (Flag OFF by default)"]
        SIG["Marqo/marqo-fashionSigLIP INT8 ONNX\n+ SQLite/RAM LRU EmbeddingCache"]
        HEAD["Optional Residual Compatibility Head\n(Separate Flag; BLOCKED for Indian Ethnic)"]
        SIG --> HEAD
    end

    GA --> M2
    HC --> M2

    subgraph CORE["Compatibility Evaluation Core"]
        V2["Outfit Intelligence v2 (Flag OFF by default)\nAll-Pairs Graph G=(V,E), Weakest-Link Bottleneck,\nColour/Silhouette/Fabric/Season/Indian-Ethnic/Fusion,\nConfidence Shrinkage, MMR Diversity"]
        V1["Fallback / Current Default: baseline_7dim_v1\n(7-Dim Weighted + CIELAB/CIEDE2000)"]
        V2 -.->|"Disabled or Runtime Exception"| V1
    end

    HC --> CORE
    M2 -->|"Bounded Visual Signal (<=25% cap)"| CORE
    CORE -->|"Whole-Outfit Summary + Ranked Categories"| PRES["RecommendationPresentationAgent\n(Gemini -> Ollama)"]
    PRES --> FE["React MatchOutfitPage (/match-outfit)\nClean Complete-Outfit Banner + Cards"]

    M3["Model 3 (LightGBM LambdaMART + Classifier)\nSTRICTLY DISABLED — PROMOTION_BLOCKED (0/300 real events)\nExcluded from Production Request Path"]
    style M3 fill:#3a1f1f,stroke:#c0392b,color:#fff
```

---

## 3. Feature Flag Configuration (All OFF by Default)

| Environment Variable | Default | Component | Safeguard / Fallback |
| :--- | :---: | :--- | :--- |
| `ML_OUTFIT_INTELLIGENCE_V2_ENABLED` | **`false`** | Outfit Intelligence v2 (whole-outfit graph + relational scoring + MMR) | Automatic fallback to `baseline_7dim_v1` |
| `ML_MODEL1_DETECTOR_ENABLED` | **`false`** | Model 1 (`yainage90/fashion-object-detection`, Conditional-DETR-R50) | Lazy-loaded, RAM-guarded (`>=2.0 GB`), session-cached; falls back to OpenCV |
| `ML_MODEL1_SCORE_THRESHOLD` | `0.45` | Model 1 detection confidence threshold | Configurable (`0.45–0.50` approved range) |
| `ML_MODEL2_VISUAL_MATCHER_ENABLED` | **`false`** | Model 2 (`Marqo/marqo-fashionSigLIP` INT8 ONNX + `EmbeddingCache`) | Lazy-loaded, bounded `<=25%` visual contribution; falls back to CIEDE2000/rule visual score |
| `ML_MODEL2_PROJECTION_HEAD_ENABLED` | **`false`** | Model 2 Low-Rank Residual Compatibility Adapter (~75K params) | Separately flagged and **hard-disabled for Indian ethnic outfits** |
| `ML_MODEL3_RANKER_ENABLED` | **`false`** | Model 3 (LightGBM LambdaMART + Classifier) | **Hard-locked OFF** (`PROMOTION_BLOCKED`, not wired into production ranking) |
| `ML_MIN_AVAILABLE_RAM_GB` | `2.0` | RAM safety guard before lazy-loading Model 1 or Model 2 | Prevents OOM by falling back cleanly when free RAM drops below threshold |

Verified live at `http://127.0.0.1:5000/api/match/capabilities` and `http://localhost:5173/api/match/capabilities` (`HTTP 200`):
- `active_engine`: `"baseline_7dim_v1"`, `v2_feature_flag_enabled`: `false`
- `model_1_garment_detector`: `available: true`, `loaded: false`, `enabled: false`
- `model_2_visual_matcher`: `available: true`, `loaded: false`, `enabled: false`, `max_visual_weight_cap: 0.25`, `projection_head.disabled_for_indian_ethnic: true`
- `model_3_compatibility_ranker`: `enabled: false`, `in_production_path: false`, `promotion_gate_status: "PROMOTION_BLOCKED"`, `genuine_trainable_feedback_events: 0`
- **Secret & Path Audit:** Zero API keys, tokens, credentials, or local filesystem paths appear anywhere in the `/api/match/capabilities` JSON payload.

---

## 4. Before / After Compatibility Evaluation

> **Disclosure:** Complete-outfit quality comparisons use curated expert-authored fixtures (`CURATED_EXPERT_TEST_FIXTURES`, 16 scenarios / 36 outfits from Stage 6) and controlled end-to-end integration fixtures (5 scenarios / 9 target category rankings in Stage 7). Genuine user feedback count is currently **`0`**; these metrics are **not** real-world user click/satisfaction accuracy.

### Curated Complete-Outfit Coherence Benchmark (Stage 6, 16 Scenarios / 36 Outfits)

| Metric | Baseline (`baseline_7dim_v1`) | Outfit Intelligence v2 (`outfit_intelligence_v2`) | Delta |
| :--- | :---: | :---: | :---: |
| **Top-1 Complete-Outfit Accuracy** | 93.75% (`15/16`) | **100.00% (`16/16`)** | **`+6.25 pp`** |
| **Pairwise Outfit Ranking Accuracy** | 94.74% | **100.00%** | **`+5.26 pp`** |
| **Mean NDCG** | 0.9819 | **1.0000** | **`+0.0181`** |
| **Avg Ideal-vs-Worst Score Margin** | +12.40 pts | **+27.62 pts** | **`+15.22 pts` (2.23×)** |
| **Deliberate Conflict Recall** | 18.75% (`3/16`) | **100.00% (`16/16`)** | **`+81.25 pp`** |
| **Recommendation Diversity (ILD)** | 0.333 | **0.600** | **`+0.267` (+80%)** |
| **Hard Constraint Violations** | **0.00%** | **0.00%** | **Preserved (`0%`)** |
| **Pure Scoring CPU Latency / Outfit** | 0.214 ms | 0.678 ms (`p95: 0.92 ms`) | +0.464 ms |

### Four-Configuration End-to-End Pipeline Comparison (Stage 7, 5 Scenarios / 9 Category Rankings)

| Configuration | Top-1 Acc | Hard Violations | Whole-Outfit Score | Avg Latency (ms) | p95 Latency (ms) | Warm Rerun (ms) | Process RSS (MB) | Key Capability Added |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1. Baseline Only** (current default) | `9/9` (100%) | **0** | `N/A` (isolated categories) | 93.46 | 217.93 | 61.95 | 243.5 (`+9.2`) | Deterministic 7-dim baseline |
| **2. Outfit Intelligence v2 Only** | `9/9` (100%) | **0** | **84.04** (calibrated conf.) | **91.88** | **200.40** | 64.49 | **248.3 (`+4.7`)** | Whole-outfit graph, silhouette/fabric/fusion/ethnic rules, conflicts, MMR, confidence |
| **3. V2 + Model 1** (`thr=0.45`) | `9/9` (100%) | **0** | **84.04** | 2152.71 *(incl. cold load)* | 6440.05 | **98.36** (`M1Cache=True`) | 876.0 (`+627.7`) | Real garment bounding boxes & multi-garment region detection (`2` garments on fusion asset) |
| **4. V2 + Model 1 + Model 2** *(warm SQLite cache)* | `9/9` (100%) | **0** | **83.98** | **522.38** | 683.16 | **478.65** (`M1Cache=True`, `7` M2 hits) | 881.5 (`+5.5` warm; `+301.7` cold ONNX load) | Bounded (`<=25%`) SigLIP INT8 visual similarity + SQLite/RAM LRU cache (`100%` hit rate warm) |

*Note on Model 2 cold vs. warm load:* During the cold-cache run (`task-389`), loading `Marqo/marqo-fashionSigLIP` INT8 ONNX and encoding 4 fresh product images took `3454.07 ms` on the first request with `+301.7 MB` RSS (`494.9 → 796.6 MB`). On the subsequent run (`task-402`) with those 8 vectors persisted in SQLite, all `25/25` lookups served directly from `EmbeddingCache` (`hit_rate: 1.0`, `0` fresh encodings, ONNX runtime stayed unloaded, `+5.5 MB` RSS delta).

---

## 5. End-to-End Test Results

| Verification Suite | Scope | Result |
| :--- | :--- | :---: |
| **Stage 7 Integration Tests** (`backend/test_stage7_integration.py`) | Feature flags, secret/path-safe capabilities, Model 1 & Model 2 fallbacks, visual cap `<=25%`, Indian ethnic projection-head block, V2 scoring & fallback, Model 3 exclusion, default rollback parity | **15/15 PASSED** |
| **Existing Backend Regression Suite** (`test_match_my_outfit`, `test_fastapi_ai_migration`, `test_shopping_studio`) | Match My Outfit, Gemini/Ollama routing, Shopping Studio, Hybrid Router | **47/47 PASSED** (**62/62 total** in `2.097s`) |
| **Frontend Production Build** (`frontend-v2`: `npm run build` → `tsc -b && vite build`) | TypeScript strict type-checking + Vite production bundle | **PASSED** (`0` errors, `1.72s`) |
| **4-Configuration E2E Pipeline Harness** (`verify_stage7_e2e.py`) | All 4 flag combinations across 5 domain scenarios + cold/warm cache verification | **PASSED** (`9/9` across all 4 configs, `0` hard violations) |
| **Live Server HTTP Probes** | `/health`, `/api/ai/status`, `/api/match/capabilities`, `localhost:5173/`, `/match-outfit`, Vite `/api/match/capabilities` proxy | **6/6 HTTP 200 OK** |

---

## 6. Indian Ethnic and Western Outfit Test Results

| Scenario ID | Domain | Base Garment & Context | V2 Whole-Outfit Score | Confidence | Model 1 Detections | Result |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| `E2E_01_indian_kurta` | **Indian Ethnic** | Emerald festive kurta + gold/ivory palazzo & juttis | **82.5** *(82.3 w/ M2)* | `0.61` | 1 box | `2/2` correct; projection head blocked; athletic/clashing options rejected |
| `E2E_02_indian_saree` | **Indian Ethnic** | Crimson Kanjeevaram silk saree + gold zari blouse & kolhapuri/heels | **88.0** *(86.7 w/ M2)* | `0.62` | 1 box | `2/2` correct; redundant dupatta & sneakers penalized; projection head blocked |
| `E2E_03_western_office` | **Western Formal** | Structured navy blazer + tailored trousers & leather loafers | **77.0** *(78.3 w/ M2)* | `0.61` | 1 box | `2/2` correct; casual/neon conflicts demoted; budget cap respected |
| `E2E_04_indo_western_fusion` | **Indo-Western Fusion** | Embroidered tunic/kurta + tailored wide trousers + oxidized silver/mules | **88.4** *(88.8 w/ M2)* | `0.63` | **2 boxes** (multi-garment!) | `2/2` correct; intentional fusion rewarded without Western/ethnic false conflict |
| `E2E_05_sparse_missing_attrs` | **Western Casual (Sparse)** | Minimal attributes (missing fabric, pattern, silhouette) | **84.3** *(83.8 w/ M2)* | **`0.52`** (lowered!) | 1 box (cache hit) | `1/1` correct; confidence appropriately shrunk (`0.52` vs `0.61–0.63`) |

---

## 7. CPU Latency, RAM, and Cache Measurements

- **System Baseline (post-verification):** 14 logical CPU cores, `23.50 GB` total RAM, `5.99 GB` free during peak dual-model run (`~6.56 GB` before), `122.68 GB` free disk on `C:`.
- **Outfit Intelligence v2 Overhead:** Effectively **zero** (`91.88 ms` vs `93.46 ms` baseline end-to-end; `+4.7 MB` RSS). Sub-millisecond (`0.678 ms`) graph evaluation per outfit.
- **Model 1 (`yainage90/fashion-object-detection`) Cost & Caching:**
  - Cold model load + first CPU inference: `7796.21 ms`, `+627.7 MB` RSS.
  - Warm per-image CPU inference (new image): `847.6–1015.39 ms`.
  - Session LRU cache hit (repeat image): **`98.36 ms`** (~10× faster than fresh detection).
- **Model 2 (`Marqo/marqo-fashionSigLIP` INT8 ONNX) Cost & Caching:**
  - Cold ONNX INT8 load + 4 fresh candidate encodings: `3454.07 ms`, `+301.7 MB` RSS.
  - Warm SQLite + RAM LRU cache: **`100%` hit rate** (`25/25` hits, `0` fresh encodings, ONNX model stays unloaded, `+5.5 MB` RSS delta).

---

## 8. Failure and Fallback Verification

Every failure mode was explicitly tested (unit tests in `test_stage7_integration.py` + live sandboxed network-isolation run `task-389`):

1. **Model 1 Network/Load Failure (Verified Live & Unit-Tested):** When `transformers` hit `httpx.ConnectError` offline (`task-389`), `OptionalGarmentDetector` caught the exception, logged a warning, and silently fell back to OpenCV (`9/9` top accuracy, `0` hard constraint violations, `0` HTTP errors).
2. **Model 1 Low-RAM / Low-Confidence Fallback:** RAM guard (`min_available_ram_gb=2.0`) and empty-detection checks cleanly return `used_model: false` and preserve OpenCV segmentation.
3. **Model 2 Unavailable / Image Fetch Failure:** Failed product image downloads or ONNX load errors return empty visual scores without breaking ranking; CIEDE2000 + rule-based visual scoring stays authoritative.
4. **Model 2 Indian Ethnic Projection-Head Guard:** Verified via unit tests and capabilities payload that `compute_pair_compatibility()` refuses to apply the Western-trained projection head whenever `is_indian_ethnic=True`.
5. **Outfit Intelligence v2 Runtime Exception Fallback:** Simulated runtime error inside `evaluate_complete_outfit()` triggered automatic fallback to `baseline_7dim_v1` with `engine_version: "baseline_7dim_v1"` and uninterrupted recommendations.
6. **Default Flag Rollback Parity:** With all flags OFF (the current state), `MatchMyOutfitService` restores exact pre-Stage-7 `baseline_7dim_v1` behavior (`whole_outfit_evaluation: None`, `model1_used: False`, `model2_used: False`, `model3_enabled: False`).

---

## 9. Known Limitations

1. **Zero Genuine Production Feedback (`0 / 300`):** Personalised ranking (Model 3) cannot be trained or evaluated on real users yet. All benchmark figures reflect curated expert test fixtures, not live human styling acceptance.
2. **Transformers 5.x Offline Backbone Check for Model 1:** `ConditionalDetrConfig.__post_init__` invokes `hf_api().repo_exists("resnet50")` during cold load; if the host machine is completely offline when Model 1 is first loaded, Model 1 safely falls back to OpenCV until online (once loaded in memory, inference is 100% offline).
3. **CPU Latency & RAM Footprint of Optional Deep Models:** Model 1 adds `~628 MB` RAM and `~0.85–1.0 s` per new image on CPU (`~7.8 s` cold load); Model 2 adds `~302 MB` RAM on cold ONNX load (mitigated substantially by persistent SQLite `EmbeddingCache`).
4. **Product Attribute Extraction From Retail Titles:** Live shopping results sometimes omit fabric, fit, or pattern in retailer titles; Outfit Intelligence v2 mitigates this via confidence shrinkage (`confidence_score`) rather than guessing.
5. **Indian Ethnic Visual Compatibility Data Gap:** The Model 2 Low-Rank Residual Compatibility Adapter was trained on Western Polyvore splits and therefore remains hard-blocked on Indian ethnic outfits until an Indian-ethnic compatibility dataset is curated.

---

## 10. Production Readiness Recommendation

All Stage 7 integration, regression, build, fallback, and security checks **PASSED**. **No optional flags have been silently enabled**—every new feature remains OFF by default awaiting your explicit sign-off.

### Recommended Staged Activation Plan (Pending Your Approval)

| Priority | Feature Flag | Recommendation | Rationale |
| :---: | :--- | :--- | :--- |
| **1 (Ready Now)** | `ML_OUTFIT_INTELLIGENCE_V2_ENABLED=true` | **RECOMMENDED FOR ACTIVATION** | Largest quality gain (`100%` conflict recall vs `18.75%`, `2.23×` score margin, whole-outfit graph, Indian ethnic + fusion rules, MMR diversity, clean UI banner) with **zero latency penalty (`91.88 ms`)** and **`+4.7 MB` RAM**. Automatic fallback to v1 preserved. |
| **2 (Optional / Opt-in)** | `ML_MODEL2_VISUAL_MATCHER_ENABLED=true` | **OPTIONAL (Enable if `+302 MB` cold RAM is acceptable)** | Adds bounded (`<=25%`) SigLIP INT8 visual similarity with persistent SQLite caching (`100%` warm hit rate). Keep `ML_MODEL2_PROJECTION_HEAD_ENABLED=false` initially. |
| **3 (Optional / Heavy CPU)** | `ML_MODEL1_DETECTOR_ENABLED=true` | **KEEP OFF BY DEFAULT (Enable selectively for multi-garment testing)** | High accuracy (`mAP@50 0.8748`) and multi-garment detection, but adds `~628 MB` RAM and `~1 s` CPU per new image (`~7.8 s` cold load). Keep OpenCV + Gemini Vision default for fast everyday latency unless multi-garment cropping is prioritized. |
| **4 (Blocked)** | `ML_MODEL3_RANKER_ENABLED=false` | **KEEP STRICTLY DISABLED** | Promotion gate remains `PROMOTION_BLOCKED` until `>=300` genuine feedback events, `>=50` sessions, `>=15` users, leak-free held-out evaluation, and verified lift over Outfit Intelligence v2. |
