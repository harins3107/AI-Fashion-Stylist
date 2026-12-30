# Stage 5 Comparative Evaluation Report — Model 3 (Personalised Compatibility Ranker)

> [!CAUTION]
> **SYNTHETIC PIPELINE VALIDATION ONLY:** `backend/output/matching/feedback.json` currently contains **0 genuine user feedback events**. Every trained model metric in this report was generated using **explicitly tagged synthetic test fixtures (`is_synthetic: true`)** strictly to validate feature extraction, leakage-free splitting, cross-validation, calibration, latency, and promotion-gate logic. **These numbers are NOT real-world personalisation accuracy and MUST NOT be used to deploy any model to production.**

**Date (UTC):** 2026-12-23  
**Hardware:** Intel Core Ultra 5 225H (14 logical cores), 23.50 GB RAM, CPU-only (`lightgbm 4.7.0`, `xgboost-cpu 3.2.0`, `scikit-learn 1.9.1`), Windows 11  
**Fixed Seed:** `42`  
**Raw JSON Report:** [model3_ranker_synthetic_validation_seed42.json](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/backend/ml/evaluation/reports/model3_ranker_synthetic_validation_seed42.json)  
**Reproducible Code:**
- Feature extractor & train-fit-only preprocessor: [ranker_features.py](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/backend/ml/preprocessing/ranker_features.py)
- Synthetic fixture generator (isolated from production feedback): [synthetic_feedback_fixtures.py](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/backend/ml/datasets/synthetic_feedback_fixtures.py)
- Production promotion gate: [promotion_gate.py](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/backend/ml/models/promotion_gate.py)
- Training & sequential benchmarking script: [train_model3_ranker.py](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/backend/ml/training/train_model3_ranker.py)
- Offline validation checkpoints (blocked from production): `backend/ml/checkpoints/model3_ranker_synthetic_validation_only/`

---

## 1. Real Feedback & Schema Audit

- **Production Feedback File:** `backend/output/matching/feedback.json` → **Does not exist (`0` genuine records)**.
- **Schema Verification:** Confirmed [MatchFeedbackRecord](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/backend/matching/models.py#L286-L320) + [service.py](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/backend/matching/service.py) capture all 7 compatibility dimensions, adaptive weights, harmony rule, hard-constraint flag, rank position (audit-only), price/budget ratio, rating, URL type, cultural context, and model version (`deterministic_v1`).
- **Real Feedback Promotion Gate Status:** **`PROMOTION_BLOCKED`** (`0/300` genuine trainable events, `0/50` sessions, `0/15` users).

---

## 2. Feature, Label & Missing-Value Documentation

### Target Label Definition
- `label = 1`: `feedback_type == "like"` (`29.71%` positive rate in synthetic fixtures; class imbalance handled via `class_weight="balanced"` / `scale_pos_weight = 2.3962`).
- `label = 0`: `dislike`, `fit_comfort_mismatch`, `color_style_unsuitable`, `request_alternatives` (`70.29%`).

### Model Input Features (27 Numeric + 6 Categorical)
- **7 Compatibility Dimensions (reused untouched from `compatibility_engine.py`):** `color_harmony`, `style_compatibility`, `occasion_compatibility`, `visual_compatibility`, `personal_profile_fit`, `user_preferences`, `budget_availability`.
- **7 Adaptive Weights:** `w_color_harmony` … `w_budget_availability` from `weights_used`.
- **Context & Missingness Indicators (9):** `price_to_budget_ratio` (`8.79%` missing → explicit `has_price`), `rating` (`14.58%` missing → explicit `has_rating`), `visual_embedding_score` (`30.0%` missing → explicit `has_visual_embedding`), `is_direct_url`, `profile_available`, `alternatives_offset`.
- **Safe Non-Leaky Engineered Interactions (4):** `min_core_3dim = min(color, style, occasion)`, `std_7dim`, `color_x_occasion`, `budget_headroom = 1 - price_to_budget_ratio` (`8.79%` missing).
- **Categorical Features (6, `OneHotEncoder(handle_unknown="ignore")` fit strictly on train):** `target_category`, `garment_main_category`, `garment_cultural_context`, `garment_formality`, `harmony_rule`, `retailer_id`.

### Explicitly Excluded Leakage Columns (14)
`feedback_id`, `feedback_type`, `reason_note`, `rank_position` (position bias from prior ranker), `compatibility_score` (derived summary), `deterministic_baseline_score`, `user_id`, `session_id`, `product_id`, `product_title`, `created_at`, `is_synthetic`, `synthetic_fixture_tag`, `label`.

---

## 3. Leakage Audit Results (`PASSED`)

| Check | Result | Verification Detail |
| :--- | :---: | :--- |
| **Split Unit** | **User-Disjoint (`user_id`)** | 24 train users (`120` sessions / `1,440` rows), 8 val users (`40` / `480`), 8 test users (`40` / `480`) |
| **User / Session / Product Overlap** | **`0` / `0` / `0`** | Strictly disjoint across train, val, and test |
| **Forbidden Columns in `X`** | **`0`** | Verified programmatically against `FORBIDDEN_LEAKAGE_COLUMNS` |
| **Preprocessor Fit Scope** | **Train-Only** | Median imputer, StandardScaler, and OneHotEncoder fit strictly on `X_train` (and separately inside every CV fold) |
| **Hard Constraints** | **Pre-Ranking Only** | All candidates verified `hard_constraints_passed == True`; learned models cannot override budget, stock, URL, category, or comfort exclusions |

---

## 4. Model Comparison (SYNTHETIC FIXTURES — Pipeline Validation Only)

### A. 5-Fold User-Grouped Cross-Validation (`32` Users, `160` Sessions, `1,920` Rows) vs. Held-Out Test (`8` Users, `40` Sessions, `480` Rows)

| Model | CV ROC-AUC (5-Fold) | CV PR-AUC | CV NDCG@5 | Test ROC-AUC (95% CI) | Test PR-AUC (95% CI) | Test F1 (P / R) | Test NDCG@5 (95% CI) | Test Recall@5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Deterministic 7-Dim Baseline** | 0.7051 ± 0.031 | 0.5036 | 0.5892 ± 0.049 | **0.7415** `[0.696, 0.789]` | **0.5328** `[0.448, 0.615]` | 0.541 (0.448 / 0.685) | **0.6687** `[0.584, 0.735]` | 0.6958 |
| **Logistic Regression (L2)** | 0.7325 ± 0.030 | **0.5405** | 0.6414 ± 0.051 | 0.7290 `[0.685, 0.776]` | 0.4963 `[0.424, 0.584]` | 0.538 (0.449 / 0.671) | 0.6497 `[0.576, 0.728]` | **0.7026** |
| **LightGBM Classifier** | 0.7281 ± 0.030 | 0.5197 | 0.6372 ± 0.063 | 0.7234 `[0.679, 0.768]` | 0.5175 `[0.441, 0.605]` | **0.562** (0.434 / 0.797) | 0.6075 `[0.539, 0.677]` | 0.6430 |
| **LightGBM LambdaMART** | 0.7277 ± 0.036 | 0.5286 | **0.6545** ± 0.054 | 0.7263 `[0.682, 0.776]` | 0.5085 `[0.432, 0.605]` | 0.548 (0.434 / 0.741) | 0.6104 `[0.544, 0.675]` | 0.6285 |
| **XGBoost CPU Classifier** | **0.7339** ± 0.026 | 0.5327 | 0.6393 ± 0.046 | 0.7297 `[0.686, 0.774]` | 0.5101 `[0.438, 0.608]` | 0.521 (0.456 / 0.608) | 0.6315 `[0.564, 0.697]` | 0.6604 |
| **XGBoost CPU Ranker (`rank:ndcg`)** | 0.7283 ± 0.031 | 0.5194 | 0.6513 ± 0.053 | 0.7120 `[0.669, 0.762]` | 0.5090 `[0.433, 0.599]` | 0.504 (0.424 / 0.622) | 0.6217 `[0.563, 0.690]` | 0.6333 |

### B. Calibration, Overfitting Diagnostics & CPU Resource Footprint

| Model | Brier Score | ECE (10-bin) | Train → Val → Test AUC | Overfit Gap (Train−Test AUC) | Train Time (CPU) | Batch-20 Inference (mean / p95) | Peak RSS | Checkpoint Size |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Deterministic Baseline** | N/A | N/A | `0.691 → 0.756 → 0.742` | `-0.0508` (0 learned params) | `0.000 s` | `0.005 / 0.005 ms` | 166.8 MB | 0 KB |
| **Logistic Regression** | 0.2013 | 0.1254 | `0.758 → 0.763 → 0.729` | **`+0.0293`** (lowest variance) | `0.022 s` | `0.219 / 0.226 ms` | 169.4 MB | 8.3 KB |
| **LightGBM Classifier** | **0.1926** | **0.0993** | `0.829 → 0.770 → 0.723` | `+0.1051` | `0.061 s` | `0.308 / 0.367 ms` | 172.8 MB | 82.2 KB |
| **LightGBM LambdaMART** | N/A (ranking logit) | N/A | `0.806 → 0.757 → 0.726` | `+0.0797` | **`0.038 s`** | `0.423 / 0.763 ms` | 174.3 MB | **63.6 KB** |
| **XGBoost CPU Classifier** | 0.1988 | 0.1293 | `0.879 → 0.766 → 0.730` | `+0.1495` (highest overfit) | `0.126 s` | `0.355 / 0.523 ms` | 174.5 MB | 224.9 KB |
| **XGBoost CPU Ranker** | N/A (ranking logit) | N/A | `0.785 → 0.752 → 0.712` | `+0.0726` | `0.053 s` | `0.279 / 0.626 ms` | 174.2 MB | 66.7 KB |

### Key Analytical Findings
1. **CV vs. Small Test-Split Variance:** Across 5-fold user-grouped CV (160 sessions), every ML model beat the deterministic baseline on synthetic non-linear interactions (`LightGBM LambdaMART` led CV NDCG@5 at `0.6545` vs `0.5892`; `Logistic Regression` led CV PR-AUC at `0.5405`). However, on the 8-user held-out test split (40 sessions), the deterministic baseline had a high-variance draw (`0.7415` test AUC vs `0.6907` train AUC) while tree models showed `+0.08–0.15` train-test overfitting gaps.
2. **Calibration:** `LightGBM Classifier` achieved the best probability calibration (`Brier 0.1926`, `ECE 0.0993`), outperforming Logistic Regression (`0.2013` / `0.1254`) and XGBoost Classifier (`0.1988` / `0.1293`).
3. **Top Learned Features (Sanity Check):** All tree models ranked `min_core_3dim`, `color_harmony`, `color_x_occasion`, `price_to_budget_ratio`, `user_preferences`, `budget_headroom`, and `visual_embedding_score` at the top — confirming clean fashion signal with zero leakage features.
4. **Why This Validates the Promotion Gate:** Even with 2,400 synthetic rows, finite-sample variance across 8 test users caused a cold-start GBDT to underperform the deterministic baseline on held-out test — proving that **event count alone is never sufficient** and that **residual boosting (`init_score` anchored on the deterministic baseline) + strong user diversity** will be valuable when genuine feedback arrives.

---

## 5. Resource Usage Report
- **Total Stage 5 Runtime:** `13 seconds` (CPU-only, all 6 models + 5-fold CV + 500-resample bootstrap CIs).
- **Peak Process RSS:** `174.5 MB` (negligible memory footprint vs. Models 1 & 2).
- **Disk Consumption:** ~`0.08 GiB` net (`122.74 GiB` free on `C:`; synthetic fixture JSON + 5 small joblib checkpoints totaling ~446 KB).
- **No New Packages Installed** (`catboost` remains cleanly deferred).

---

## 6. Recommendation & Exact Production Readiness Requirements

### Recommended Architecture for Future Real-Data Training
- **Primary Candidate:** **LightGBM (`LGBMRanker` LambdaMART + `LGBMClassifier`)** — highest 5-fold CV NDCG@5 (`0.6545`), best probability calibration (`Brier 0.1926`, `ECE 0.0993`), fastest GBDT training (`0.038–0.061s`), sub-millisecond batch-20 CPU inference (`0.31–0.42 ms`), compact checkpoints (`64–82 KB`), and lower overfitting than XGBoost Classifier.
- **Early-Stage Low-Data Challenger:** **L2 Logistic Regression** — smallest overfitting gap (`+0.029`) and strongest CV PR-AUC (`0.5405`) at low sample counts; should always be benchmarked alongside LightGBM once genuine feedback reaches 300–800 events.
- **CatBoost:** Keep deferred — LightGBM + Logistic Regression + XGBoost CPU already cover our ranking/calibration needs cleanly.

### Production Readiness & Data Collection Strategy (Gate Remains `OFF`)
To promote Model 3 out of offline mode into production (behind a feature flag, disabled by default):
1. **Collect Genuine Feedback with `feature_snapshot`:** At least **`>= 300` genuine feedback events** (ideally `>= 1,000` for GBDT stability; `300–800` may favor L2 Logistic Regression or deterministic-anchored residual boosting).
2. **User & Session Diversity:** At least **`>= 50` distinct sessions** and **`>= 15` distinct users** across both Indian ethnic and Western garment sessions, with both positive (`like`) and explicit negative (`dislike`, `fit_comfort_mismatch`, `color_style_unsuitable`, `request_alternatives`) feedback.
3. **Additional Signal Recommended for Stronger Personalisation:** Persist **unclicked/shown companion candidates per session** (or lightweight session impression IDs) so pairwise/listwise LambdaMART has true within-session positive-vs-negative candidate sets rather than only explicitly clicked items, plus optional user-consented style/comfort preference summaries.
4. **Mandatory Offline Gate Criteria (`evaluate_promotion_gate`):**
   - `is_synthetic == False`
   - Zero user/session/product/target leakage (`leakage_audit_passed == True`)
   - Statistically verified held-out lift over the deterministic 7-dimension baseline (`NDCG@5 lift >= +0.015` and `PR-AUC lift >= +0.015`, confirmed via 5-fold user-grouped CV and held-out user split)
   - Zero regression in deterministic hard constraints (budget, stock, URL validity, category match, comfort/colour exclusions), latency, or safety.
