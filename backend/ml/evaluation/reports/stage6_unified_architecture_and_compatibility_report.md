# Stage 6 Technical Report — Outfit Compatibility Intelligence Strengthening, Unified Architecture & Controlled Integration Plan

**Date (UTC):** 2026-12-23  
**Hardware:** Intel Core Ultra 5 225H (14 logical cores), 23.50 GB RAM, CPU-only (`torch 2.13.0+cpu`, `onnxruntime 1.32.0`, `lightgbm 4.7.0`, `xgboost-cpu 3.2.0`), Windows 11  
**Raw Evaluation Metrics:** [stage6_outfit_compatibility_eval_seed42.json](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/backend/ml/evaluation/reports/stage6_outfit_compatibility_eval_seed42.json)  
**Benchmark Disclosure:** Complete-outfit evaluation uses **`CURATED_EXPERT_TEST_FIXTURES`** (16 multi-piece scenarios / 36 complete outfits) — **NOT genuine user feedback** and never reported as real-world click accuracy.

---

## 1. Deep Audit of the Existing Seven-Dimensional Compatibility Engine

Audited files: [compatibility_engine.py](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/backend/matching/compatibility_engine.py), [models.py](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/backend/matching/models.py), [service.py](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/backend/matching/service.py), [knowledge_base.py](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/backend/matching/knowledge_base.py), [prompts.py](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/backend/matching/prompts.py), [feedback_store.py](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/backend/matching/feedback_store.py), [profile_context.py](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/backend/matching/profile_context.py), and [MatchOutfitPage.tsx](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/frontend-v2/src/pages/MatchOutfitPage.tsx).

### Strengths Worth Preserving
- **Deterministic hard constraints (`passes_hard_constraints`):** Clean pre-ranking filter for valid product URLs, stock status, INR budget caps, target category tokens, excluded colours, and comfort exclusions (`no high heels`).
- **CIELAB/CIEDE2000 perceptual colour foundation** reused from `color_recommender.py`.
- **Non-dogmatic personal profile handling** (`ExtendedPersonalProfile`) and zero product fabrication.
- **Session-level garment caching** (`_SESSION_CACHE`) and backward-compatible `feature_snapshot` feedback capture.

### Ten Concrete Architectural Weaknesses Identified (With Code Evidence)
1. **Isolated Per-Category Ranking — No Whole-Outfit Graph (`service.py:422-440`):** Every `target_category` is scored only against `base_garment` independently. The engine never checks whether the chosen **footwear harmonizes with the bag/dupatta**, whether **3+ loud colours collide**, or whether **mixed gold/silver metals** clash across accessories.
2. **Colour Similarity Mistaken for Harmony & Missing Triadic/Proportion Rules (`compatibility_engine.py:216-256`):** Only checks flat `COLOR_HARMONY_MAP` membership + a small CIEDE2000 bonus. Lacks triadic hue geometry, 60-30-10 dominant/accent balance, metallic accent rules, and an anti-washout guard against identical saturated colours outside monochrome mode.
3. **Silhouette, Proportion & Neckline Interactions Ignored:** `garment.silhouette`, `garment.neckline`, `garment.sleeve_type`, and `garment.length` are extracted by Gemini Vision (`models.py:70-73`) but **never read** in `compatibility_engine.py`. Heavy embroidered necklines can receive chunky chokers, and double-voluminous silhouettes (e.g., flared Anarkali + wide palazzo, boxy oversized top + baggy wide pants) go unpenalized.
4. **Fabric, Texture & Seasonal Conflict Blindness:** `garment.fabric_appearance` is never compared with candidate fabric cues, allowing heavy winter wool/fleece to score highly alongside summer linen, or athletic mesh alongside satin/silk.
5. **No Formality Ladder or Style-Clash Penalties (`compatibility_engine.py:259-283`):** `garment.formality` is never compared against candidate formality; `_score_style_compatibility` only adds positive bonuses and never penalizes severe mismatches (e.g., running sneakers with a formal office blazer or bridal saree).
6. **Flat Indian Ethnic Logic & Missing Intentional Fusion Rules:** All Indian items share one generic keyword list (`indian_signals`). Cannot distinguish **saree** (must penalize redundant dupatta/sneakers), **lehenga**, **kurta/anarkali**, or **sherwani**, nor distinguish **intentional Indo-Western fusion** (kurta + tailored wide-leg trousers + oxidized silver + mules) from accidental style clashes.
7. **Zero Diversity-Aware Ranking:** Pure descending score sort surfaces 4–5 near-identical clones (same colour, retailer, subcategory) when one retailer dominates results.
8. **No Confidence-Aware Shrinkage for Missing Attributes:** Listings missing colour/fabric/silhouette/price still receive flat `60–70` scores with no completeness indicator.
9. **Conflated Single Score:** Aesthetic compatibility, occasion suitability, and personal/budget preference are collapsed into one scalar `compatibility_score`.
10. **Low Conflict Recall:** On our curated 16-scenario benchmark, the baseline engine flagged only **`18.75%`** of deliberate fashion conflicts (catching only hard-constraint violations) and produced a **`-3.21` negative separation margin** on Western seasonal/formal conflict scenarios.

---

## 2. Unified Architecture Diagram (Compatibility Core + Models 1, 2, 3)

```mermaid
flowchart TD
    IN["Uploaded Garment Photo / Wardrobe Item + Styling Request + Optional Profile"]

    subgraph M1_LAYER["Model 1 — Garment Detection (Optional, Feature-Flagged OFF by default)"]
        M1["yainage90/fashion-object-detection (Conditional-DETR-R50, MIT)"]
        M1_FB["Fallback: Existing OpenCV Foreground Segmentation"]
        M1 -.->|"Disabled / Low-Conf / Low-RAM"| M1_FB
    end

    IN --> M1_LAYER
    M1_LAYER -->|"Bounding Boxes + Primary Crop"| VLM["AIModelManager: Gemini Vision (Primary) -> Ollama VLM (Fallback)\nSemantic Authority (incl. Indian Ethnic Garments)"]
    VLM --> GA["GarmentAnalysisResult + StylingSpecification"]

    GA --> RET["Existing HybridShoppingRouter (SerpApi + OpenWeb Ninja)"]
    RET --> HC["Deterministic Hard Constraints (NON-NEGOTIABLE)\nBudget, Availability, Valid URL, Category, Exclusions, Comfort"]

    subgraph M2_LAYER["Model 2 — Visual Fashion Matching (Optional, Feature-Flagged OFF by default)"]
        M2["Marqo/marqo-fashionSigLIP INT8 ONNX (Apache-2.0) + SQLite/LRU EmbeddingCache"]
        M2_HEAD["Optional Western/Universal Residual Compat Head (~75K params, Separate Flag)\nBlocked for Indian Ethnic Context"]
        M2 --> M2_HEAD
    end

    GA --> M2_LAYER
    HC --> M2_LAYER

    subgraph COMP_CORE["Strengthened Outfit Compatibility Engine (v2 — Central Intelligence)"]
        BASE["Baseline 7-Dimension Compatibility Signals (CIEDE2000 + Rules + Profile)"]
        GRAPH["Whole-Outfit Compatibility Graph G=(V, E)\nAll Pairwise Edges + Weakest-Link Bottleneck + Pattern Overload\n+ 60-30-10 Colour Balance + Metal Continuity + Accessory Lift/Drag\n+ Silhouette/Neckline + Fabric/Season + Indian Ethnic & Fusion Rules"]
        SCORES["Separated Transparent Scores:\n1. Outfit Compatibility | 2. Occasion Context | 3. Personal Preference\n+ Confidence Shrinkage + MMR Diversity Reranking"]
        BASE --> GRAPH --> SCORES
    end

    HC --> COMP_CORE
    M2_LAYER -->|"Bounded Supporting Signal (<=15-25%)"| COMP_CORE

    subgraph M3_LAYER["Model 3 — Personalised LTR Ranker (HARD-GATED OFF)"]
        GATE{"Promotion Gate Passed?\n(>=300 Genuine Events, >=50 Sessions, >=15 Users,\nZero Leakage, Verified Lift over Baseline)"}
        M3["Future LightGBM LambdaMART / Classifier\n(Challenger: L2 Logistic Regression)"]
        GATE -->|"NO (Current: 0 Real Events)"| SCORES
        GATE -->|"YES (Future Approved Only)"| M3
    end

    COMP_CORE --> GATE
    SCORES --> PRES["RecommendationPresentationAgent (Gemini -> Ollama)\nConcise User-Facing Explanations (No CoT)"]
    PRES --> UI["React Frontend (/match-outfit)"]
    UI -->|"Explicit Feedback + Automatic 7-Dim feature_snapshot"| FB["backend/output/matching/feedback.json"]
```

---

## 3. Strengthened Compatibility Scoring & Graph Design (`backend/ml/compatibility/outfit_intelligence.py`)

Implemented cleanly in [outfit_intelligence.py](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/backend/ml/compatibility/outfit_intelligence.py) without modifying production defaults:

- **All-Pairs Compatibility Graph `G=(V, E)`:** Evaluates every pair `(p_i, p_j)` in a complete outfit (base↔companion AND companion↔companion such as footwear↔bag, dupatta↔footwear, kurta-neckline↔jewellery).
- **Five Relational Pairwise Dimensions per Edge:**
  1. *Colour Coordination:* CIEDE2000 + hue-wheel complementary/triadic/analogous/monochrome + metallic coordination (`gold`/`silver` treated as metallic accents, never yellow washout) + anti-washout penalty for identical saturated hues outside monochrome mode.
  2. *Silhouette & Proportion:* Fitted-vs-voluminous top/bottom balance, Anarkali-vs-palazzo/churidar rules, full-length drape vs. footwear profile, and embroidered/high neckline vs. heavy necklace vs. statement earring interactions.
  3. *Fabric, Texture & Season:* 7 visual fabric families (`sheer_delicate`, `rich_festive`, `breathable_natural`, `structured_tailored`, `denim`, `knit_cozy`, `athletic_tech`) with texture-contrast bonuses, seasonal/athletic conflict penalties, and uncertainty dampening when visually inferred.
  4. *Style, Formality & Intentional Fusion:* 0–4 formality ladder (`athletic` → `formal`/`festive`) penalizing gaps `>= 2` and `>= 3`, plus explicit Indo-Western fusion detection (kurta + tailored trousers/mules/oxidized silver).
  5. *Indian Cultural Intelligence:* Distinct pairing logic for **saree** (penalizing redundant dupattas/sneakers), **kurta/anarkali**, **lehenga**, and **sherwani/Nehru jacket**.
- **Non-Linear Whole-Outfit Interaction Terms (Not a Simple Average):**
  - **Weakest-Link Bottleneck Penalty:** Penalizes outfits where `min_edge < 65` / `< 55` so one clashing piece cannot hide behind a high average.
  - **Pattern Overload Guard:** `+3` for 1 focal statement pattern; `-7` for 2 competing busy prints; `-18` for 3+ prints.
  - **60-30-10 Colour Balance:** `+3.5` for `<=2` chromatic families grounded by a neutral; `-10` to `-14` for 3+ competing chromatic hues.
  - **Metal Continuity:** `+3` for consistent warm gold/zari or cool silver/oxidized accents across pieces; `-6` for mixed metals.
  - **Accessory Lift/Drag Diagnostic (`accessory_impact`):** Compares accessory-involving edges against core-garment edges to report whether accessories elevate or weaken the outfit.
- **Separated Scores, Confidence Shrinkage & MMR Diversity:**
  - Outputs `outfit_compatibility_score` (55% weight), `occasion_context_score` (25%), `personal_preference_score` (20%), plus `confidence_score` (`0..1`) with neutral shrinkage when `confidence < 0.55`.
  - `rerank_diverse_candidates()` applies Maximal Marginal Relevance (`lambda=0.72`) across `(color_family, retailer_id, subcategory)` clusters.

---

## 4. Quantitative Benchmark: Baseline 7-Dim vs. Outfit Intelligence v2 (`CURATED_EXPERT_TEST_FIXTURES`, 16 Scenarios / 36 Complete Outfits)

| Metric | Existing 7-Dim Baseline | Outfit Intelligence v2 (Graph) | Delta |
| :--- | :---: | :---: | :---: |
| **Top-1 Complete-Outfit Coherence Accuracy** | 0.9375 (`15/16`) | **1.0000 (`16/16`)** | **`+6.25 pp`** |
| **Pairwise Outfit Ranking Accuracy** | 0.9474 | **1.0000** | **`+5.26 pp`** |
| **Mean NDCG** | 0.9819 | **1.0000** | **`+0.0181`** |
| **Avg Ideal-vs-Worst Score Separation Margin** | +12.40 pts | **+27.62 pts** | **`+15.22 pts` (2.23×)** |
| **Deliberate Conflict Detection Recall** | 0.1875 (`3/16`) | **1.0000 (`16/16`)** | **`+81.25 pp`** |
| **Hard Constraint Violation Rate** | **0.0000 (`0%`)** | **0.0000 (`0%`)** | **Preserved (`0%`)** |
| **Avg CPU Evaluation Latency / Outfit** | 0.214 ms | 0.678 ms (`p95: 0.92 ms`) | +0.46 ms (sub-ms!) |

### Breakdown by Domain Slice (Indian Ethnic, Fusion, Western & Conflict Traps)

| Domain Slice | Scenarios | Baseline Top-1 / NDCG | V2 Top-1 / NDCG | Baseline Avg Margin | V2 Avg Margin |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Indian Ethnic** (Kurta, Saree, Lehenga, Sherwani, Anarkali) | 5 | 1.00 / 1.000 | **1.00 / 1.000** | +22.25 pts | **+38.84 pts** |
| **Indo-Western Fusion** | 1 | 1.00 / 1.000 | **1.00 / 1.000** | +7.67 pts | **+30.02 pts** |
| **Western** (Office, Summer Casual, Evening Party, Missing Attr) | 4 | 0.75 / 0.928 | **1.00 / 1.000** | **-3.21 pts** | **+21.49 pts** |
| **Conflict Traps** (Washout, Pattern, Silhouette, Neckline/Metal, 60-30-10, Hard Constraints) | 6 | 1.00 / 1.000 | **1.00 / 1.000** | +15.38 pts | **+21.95 pts** |

### Accessory Impact, Diversity & Missing-Attribute Confidence Results
- **Accessory Lift vs. Drag (`S12` — Mandarin Embroidered Maroon/Gold Kurta):**
  - Antique Gold Jhumkas + Gold Juttis → `accessory_impact = +0.59`, `0` conflicts, `overall = 85.68`.
  - Chunky Silver Bib Choker Necklace → `accessory_impact = -17.17`, `5` explicit conflicts (neckline competition + mixed gold/silver metals + accessory drag), `overall = 73.24`.
- **Diversity MMR Reranking (Top-6 from 12-Item Clone-Heavy Pool):**
  - Baseline Top-6: `ILD = 0.3333` (`5` identical Amazon Gold Juttis + 1 Mojari; 2 colours, 2 retailers, avg score `91.58`).
  - V2 MMR Top-6: **`ILD = 0.6000` (+80% diversity)** (3 colours, 3 retailers, 3 subcategories, avg score `91.17` — only `-0.41` relevance trade-off).
- **Missing-Attribute Confidence Calibration (`S16`):** Complete metadata outfit confidence **`0.89`** vs. sparse listing confidence **`0.26`** (shrinks extreme scores safely toward neutral).

---

## 5. Controlled Optional Integration Architecture, Feature Flags & Fallbacks

All three ML models and `Outfit Intelligence v2` are encapsulated behind independent flags in [ml_feature_flags.py](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/backend/ml/inference/ml_feature_flags.py) — **ALL default to `false`**:

| Component | Env Feature Flag (Default) | Selected Artifact & License | Automatic Fallback Trigger & Behavior |
| :--- | :--- | :--- | :--- |
| **Model 1 — Garment Detector** | `ML_MODEL1_DETECTOR_ENABLED` (`false`), `ML_MODEL1_SCORE_THRESHOLD` (`0.45`) | `yainage90/fashion-object-detection` (MIT; ModaNet/Fashionpedia provenance caveat) via [garment_detector.py](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/backend/ml/inference/garment_detector.py) | Disabled / RAM `<2 GB` / load error / 0 confident detections → falls back cleanly to OpenCV foreground segmentation; Gemini/Ollama remain semantic authorities |
| **Model 2 — Visual Matcher** | `ML_MODEL2_VISUAL_MATCHER_ENABLED` (`false`) | `Marqo/marqo-fashionSigLIP` INT8 ONNX (`195.6 MiB`, Apache-2.0) + SQLite/LRU `EmbeddingCache` via [visual_matcher.py](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/backend/ml/inference/visual_matcher.py) | Disabled / RAM `<2 GB` / inference error → falls back cleanly to deterministic texture & CIELAB scoring |
| **Model 2 — Western Compat Head** | `ML_MODEL2_PROJECTION_HEAD_ENABLED` (`false`) | `compat_projection_head.pt` (`297 KB`, ~75K params, Polyvore Apache-2.0) | Strictly blocked when `cultural_context == "indian"` (`verified: blocked=True`); only active for `western`/`universal` when explicitly enabled |
| **Model 3 — Personalised Ranker** | `ML_MODEL3_RANKER_ENABLED` (`false`, hard-locked) | LightGBM LambdaMART/Classifier (challenger: L2 Logistic Regression) via [promotion_gate.py](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/backend/ml/models/promotion_gate.py) | Hard-locked `false` unless `>=300` genuine events, `>=50` sessions, `>=15` users, zero leakage, and verified held-out lift over baseline; falls back to deterministic engine |
| **Outfit Intelligence v2** | `ML_OUTFIT_INTELLIGENCE_V2_ENABLED` (`false`) | [outfit_intelligence.py](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/backend/ml/compatibility/outfit_intelligence.py) | Deterministic whole-outfit graph, MMR diversity, separated sub-scores; never overrides `passes_hard_constraints()` |

---

## 6. Known Limitations & Cases Requiring Human Fashion Judgement

1. **Curated Fixtures ≠ Real User Validation:** Our `100%` v2 ranking score on 16 curated expert fixtures proves architectural logic and conflict detection work cleanly—it does **not** measure real-world user click/purchase preference. Real-world validation requires collecting genuine user feedback (`>=300` events, `>=50` sessions, `>=15` users) via the upgraded `feature_snapshot` store.
2. **Text-Derived Product Attributes:** Real shopping listings from SerpApi / Amazon / Meesho / Westside sometimes have terse or noisy titles that omit fabric, silhouette, or exact metallic finish; confidence-aware dampening mitigates over-penalizing incomplete listings, and optional Model 2 embeddings help bridge sparse text.
3. **Intentional Avant-Garde / Rule-Breaking Styling:** Deliberate maximalism (e.g., high-fashion pattern-on-pattern clashing, sneakers paired with a modern fusion saree for streetwear editorial looks, or mixed-metal boho stacking) is subjective and depends on personal taste—the system therefore surfaces gentle conflict notes rather than hard-banning aesthetic choices (only explicit user constraints are hard bans).
4. **Regional Indian Craft Nuances:** Fine regional distinctions (e.g., Kanjeevaram vs. Maheshwari drape conventions, temple jewellery vs. Meenakari vs. Kundan regional pairings) remain best handled by **Gemini Vision / Ollama VLM** and curated human styling notes rather than rigid heuristics.
5. **Model 3 Readiness:** Zero genuine feedback events exist today; Model 3 stays disabled until genuine multi-user feedback satisfies all 6 promotion gate criteria.
