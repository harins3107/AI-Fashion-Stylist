# Controlled Real-User Pilot Operation Plan & Quality Monitoring Runbook

**Effective Date (UTC):** 2026-12-23  
**Prior Stage Status:** Stage 10.1 — **CLOSED AND APPROVED WITH CONDITIONS** ([stage10_1_pilot_readiness_report.md](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/backend/ml/evaluation/reports/stage10_1_pilot_readiness_report.md))  
**Current Phase:** Controlled Real-User Pilot Operation (Genuine Feedback Collection Only — **No Model 3 Training, No Stage 11 Changes**)  
**Current Baseline:** [stage10_quality_monitoring_report.md](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/backend/ml/evaluation/reports/stage10_quality_monitoring_report.md) (`genuine_events: 0`, `distinct_sessions: 0`, `distinct_users: 0`, `sample_sufficiency: no_data`, `Model 3: PROMOTION_BLOCKED`)

---

## 1. Preserved Pilot Architecture & Feature-Flag Lock

Verified live on `http://127.0.0.1:5000/api/match/capabilities` (root `.env` untouched):

| Component / Flag | Approved Pilot State | Notes |
| :--- | :---: | :--- |
| `ML_OUTFIT_INTELLIGENCE_V2_ENABLED` | **`true`** | Active central compatibility engine (`2.0.0`); automatic fallback to `baseline_7dim_v1` preserved |
| `ML_MODEL1_DETECTOR_ENABLED` | **`false`** | Heavy detector disabled (`loaded: false`) |
| `ML_MODEL2_VISUAL_MATCHER_ENABLED` | **`false`** | FashionSigLIP disabled (`loaded: false`) |
| `ML_MODEL2_PROJECTION_HEAD_ENABLED` | **`false`** | Projection head disabled |
| `ML_MODEL3_RANKER_ENABLED` | **`false`** | Hard-locked OFF (`in_production_path: false`, `PROMOTION_BLOCKED`) |
| Gemini / Ollama AI Providers | **Unchanged** | Gemini primary (`gemini-3.5-flash-lite`) -> Ollama fallback (`qwen3.5:4b`) |
| Hard Constraints & Session Exclusions | **Active** | Deterministic budget, stock, URL, category, colour, comfort, and canonical cross-provider session exclusions |

No changes to recommendation logic, hard constraints, or unrelated modules may be introduced during the pilot without explicit approval.

---

## 2. Pilot Server Operation & Storage Runbook

### Single-Worker Launch Commands (Mandatory `--workers 1`)
From `C:\Users\Harin\Projects\IDP\AI-Fashion-Stylist`:
```powershell
# 1. FastAPI Backend (EXACTLY one worker so threading.Lock + atomic JSON writes stay serialized)
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 5000 --workers 1

# 2. Frontend UI (separate terminal)
Set-Location frontend-v2
npm run dev -- --host 127.0.0.1 --port 5173 --strictPort
```
*(Both servers are already running cleanly on ports `5000` and `5173` in single-worker mode.)*

### Feedback Persistence, Backup & Restoration
- **Primary Store:** `backend/output/matching/feedback.json` (atomic `.tmp` -> `os.replace`, bounded to `10,000` records).
- **Automatic Rolling Backup:** `backend/output/matching/feedback.json.bak` (auto-restores if primary JSON is ever corrupted, quarantining bad data to `feedback.json.corrupt.<timestamp>`).
- **Recommended Periodic Manual Backup (Daily / After Each Pilot Wave):**
  ```powershell
  $stamp = Get-Date -Format "yyyyMMdd_HHmmss"
  New-Item -ItemType Directory -Force -Path backend\output\matching\backups | Out-Null
  if (Test-Path backend\output\matching\feedback.json) {
      Copy-Item backend\output\matching\feedback.json "backend\output\matching\backups\feedback_$stamp.json"
  }
  ```
- **Manual Restoration (if ever needed):** Stop uvicorn (`--workers 1`), copy the chosen backup over `backend\output\matching\feedback.json`, restart uvicorn, and verify via `GET http://127.0.0.1:5000/api/match/quality-monitor`.
- **Future Multi-Worker / Cloud Migration Prerequisite (Documented Only — Do NOT Migrate During Pilot):** Before deploying across multiple uvicorn workers or multiple containers, migrate `MatchFeedbackStore` behind its existing interface to a Supabase/PostgreSQL `match_feedback` table with a `UNIQUE` deduplication index and Row-Level Security (`auth.uid() = user_id`).

---

## 3. Pre-Pilot Interactive Supabase Authentication Verification Checklist

Before counting authenticated-user metrics toward the `>= 15` distinct-user gate, run one controlled manual check with a real Supabase pilot account (and delete the test account's probe record afterward):

1. Open `http://127.0.0.1:5173/login` and sign in with a real Supabase account.
2. Navigate to `/match-outfit`, select or upload a garment, and generate real outfit recommendations.
3. Submit one explicit feedback action (e.g., `Like` or `Save` outfit) and confirm the green confirmation notice appears.
4. Confirm in `GET /api/match/feedback` (with the user's `Authorization: Bearer <token>`) that:
   - `user_id` equals the verified Supabase account UUID (NOT `"guest"` and NOT any client-supplied value).
   - `feature_snapshot`, `engine_config`, and `canonical_keys` are populated.
   - An invalid/modified Bearer token returns **`HTTP 401`**.
5. Call `DELETE /api/match/feedback` with the user's Bearer token to verify account-level deletion removes the probe event cleanly (`deleted_count >= 1`) and restores `genuine_feedback_events` to `0` before inviting real pilot users.
6. Guest users remain supported with strict `session_id` isolation (`GET` without `session_id` returns `[]`; `DELETE` without `session_id` returns `HTTP 400`).

---

## 4. Genuine Feedback Collection Guidelines

### Supported Explicit Actions Only (Zero Passive Click Inference)
All 8 explicit actions are live in Match My Outfit:
1. `like`
2. `dislike`
3. `save_outfit`
4. `choose_preferred_outfit`
5. `request_alternatives`
6. `reject_recommendation` (with or without optional PII-free reason)
7. `fit_comfort_mismatch`
8. `color_style_unsuitable`

### Target Pilot Coverage Matrix
Encourage pilot users to test natural, realistic styling needs across:
- **Fashion Domains:** Western, Indian ethnic, and Indo-Western fusion.
- **Occasions:** Casual / daytime, Work / office, College cultural, Festive / wedding, Party / evening.
- **Categories & Budgets:** Tops, bottoms, dresses, outerwear, sarees/blouses, kurtas/palazzos/dupattas, footwear, handbags/potlis, jewellery across budget ranges (`under ₹1,000`, `₹1,500–₹2,500`, `₹3,000+`).

**Strict Integrity Rules:**
- **Never** generate, seed, or inject synthetic/test feedback into `backend/output/matching/feedback.json` to accelerate gate counts.
- **Never** infer preference labels from passive link clicks (`View Product`) or UI toggles (`View compatibility breakdown`).
- Keep feedback strictly optional and unobtrusive.

---

## 5. Quality Monitoring & Periodic Pilot Reporting

### Refreshing Monitoring Reports
Run at the end of each pilot session/week (read-only, zero model loading):
```powershell
# Option A: Live aggregated endpoint (privacy-safe; zero user/session IDs)
Invoke-RestMethod http://127.0.0.1:5000/api/match/quality-monitor | ConvertTo-Json -Depth 6

# Option B: Generate timestamped Markdown + JSON quality monitoring report
.\.venv\Scripts\python.exe -m backend.ml.evaluation.generate_stage10_quality_report
```

### Guardrails for Interpretation
- When `sample_sufficiency` is `"no_data"` (`n=0`) or `"insufficient"` (`n<30`), report raw counts only; percentages/ratios remain automatically suppressed when `n < 10` (`n < 5` for subgroups).
- Always separate genuine production records (`data_environment="production"`, `is_synthetic=false`) from any excluded test/synthetic records.

### Periodic Pilot Report Checklist (Tracked Each Cycle)
1. Genuine feedback events (total + excluded non-production count)
2. Distinct authenticated users, guest share, and distinct sessions
3. Explicit feedback distribution across all 8 types
4. Domain (`indian`, `western`, `fusion`) and target-category coverage
5. Rejection reasons and fit/comfort vs colour/style mismatch trends
6. Retailer/product diversity and product availability at feedback time
7. Snapshot completeness (`complete` vs `partial` vs `missing`)
8. Progress toward Model 3 data-readiness gates
9. Operational observations (latency, provider timeouts, UI feedback issues)

---

## 6. Model 3 Data-Readiness Gates & Future Proposal Outline (Deferred)

**Model 3 remains strictly OFF and un-trained during this pilot.**

### Mandatory Minimum Data Gates
| Requirement | Minimum Threshold | Current Status |
| :--- | :---: | :---: |
| Genuine trainable feedback events (complete 7-dim snapshot) | **300** | `0 / 300` |
| Distinct sessions | **50** | `0 / 50` |
| Distinct users | **15** | `0 / 15` |
| Fashion-domain & category diversity | `>= 2` domains (`indian`/`western`/`fusion`) + broad category spread | `0` domains |
| Positive / negative signal balance | `>= 30` positive & `>= 30` negative explicit judgments | `0` pos / `0` neg |
| Leakage audit & user-disjoint split design | Zero user/session/product leakage | Pending real dataset |

### Future Model 3 Training Proposal (Prepare ONLY After All Gates Pass & Approval Is Requested)
Once genuine pilot data satisfies every gate above, prepare a formal offline training & evaluation proposal comparing:
1. **LightGBM LambdaMART** — primary learning-to-rank candidate.
2. **L2 Logistic Regression** — lower-complexity linear challenger.
3. **Outfit Intelligence v2** — active production baseline.

**Mandatory Evaluation Protocol for Future Proposal:**
- Strictly **user-disjoint** train / validation / test splits with automated leakage verification.
- Ranking metrics (**NDCG@5**), held-out preference prediction (**PR-AUC** / calibration), and domain-segmented results (**Indian ethnic**, **Western**, **Indo-Western fusion**).
- **Zero hard-constraint regressions** (deterministic constraints remain strictly pre-ranking).
- Promotion requires demonstrated, statistically meaningful held-out lift over Outfit Intelligence v2 and explicit user approval.
