# AESTHÉRA Visual Fashion Intelligence (v3 — HITL + Jewellery + Indian Ethnic) Report

## 1. Key v3 Upgrades (Ingesting User Reviews & Test Cases)
- **Enriched Kaggle Dataset:** 6052 real product images (1051 Indian Ethnic + 500 Jewellery + Western/Accessories) from `ashraq/fashion-product-images-small`.
- **Ingested HITL Review Cases:** 18 structured human-in-the-loop review cases (`backend/aesthera/hitl_reviews.json`) covering business formal vs. sports disambiguation, burgundy/wine colour boundaries, solid formal blouses/blazers, Indian ethnic sets, and companion jewellery/footwear.
- **18 Fine-Grained Categories:** Added dedicated `jewellery` class alongside `blouse_top`, `shirt`, `tshirt`, `sweater_knit`, `outerwear`, `kurta`, `saree`, `dupatta`, `kurta_set`, `dress`, `trousers`, `jeans`, `skirt`, `casual_shoes`, `heels_flats`, `bag`, and `accessories`.
- **Formal-vs-Sports Calibration:** Class-weighted usage loss (`formal ×1.35`, `sports ×0.85`) + HITL review anchors eliminate business-formal-as-sportswear misclassifications.

## 2. Unbiased Held-Out Test Results (n=908)
| Metric | Zero-Shot FashionSigLIP | Tuned AESTHÉRA v3 Adapter | Gain |
| :--- | :---: | :---: | :---: |
| **18-Class Category Accuracy** | 0.7985 | **0.9350** | **+0.1366** |
| **18-Class Category Macro-F1** | 0.7925 | **0.9366** | **+0.1440** |
| **Indian Ethnic Wear Accuracy** | 0.9494 | **0.9304** | -0.0190 |
| **Supervised Pattern Acc / Macro-F1** | — | **0.9173 / 0.8586** | Eliminates false checks |
| **Formal → Sports False-Positive Rate** | — | **0.0000** | Business formal protected |
| **Contrastive Style Retrieval R@1** | 0.8855 | **0.9229** | **+0.0374** |
| **Gender Acc / Usage Acc** | — | **0.9637 / 0.9350** | Learned Heads |

## 3. Per-Class Held-Out Test F1 Scores
| Category | Domain | Samples | Held-Out F1 |
| :--- | :--- | :---: | :---: |
| `blouse_top` | Western / Everyday | 700 | **0.8058** |
| `tshirt` | Western / Everyday | 500 | **0.8758** |
| `shirt` | Western / Everyday | 600 | **0.9831** |
| `sweater_knit` | Western / Everyday | 250 | **0.8312** |
| `outerwear` | Western / Everyday | 146 | **0.8889** |
| `kurta` | Indian Ethnic | 620 | **0.9213** |
| `saree` | Indian Ethnic | 216 | **1.0000** |
| `dupatta` | Indian Ethnic | 102 | **1.0000** |
| `kurta_set` | Indian Ethnic | 113 | **1.0000** |
| `dress` | Western / Everyday | 221 | **0.8767** |
| `trousers` | Western / Everyday | 270 | **0.9639** |
| `jeans` | Western / Everyday | 308 | **0.9890** |
| `skirt` | Western / Everyday | 56 | **0.7778** |
| `casual_shoes` | Western / Everyday | 400 | **0.9831** |
| `heels_flats` | Western / Everyday | 450 | **0.9778** |
| `bag` | Western / Everyday | 350 | **0.9907** |
| `jewellery` | Jewellery | 500 | **0.9934** |
| `accessories` | Western / Everyday | 250 | **1.0000** |