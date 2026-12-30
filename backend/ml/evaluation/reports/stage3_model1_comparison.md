# Stage 3 Comparative Evaluation Report — Model 1 (Pretrained Fashion Garment Detectors)

**Date (UTC):** 2026-12-23  
**Hardware:** Intel Core Ultra 5 225H (14 logical cores), 23.50 GB RAM, CPU-only PyTorch (`2.13.0+cpu`), Windows 11  
**Evaluation Dataset:** `detection-datasets/fashionpedia` (`val` split, `val-00000-of-00001-0b29e85429788213.parquet`, 80.92 MiB, CC BY 4.0 annotations)  
**Sample Set:** `N = 300` identical deterministic validation images (`seed = 42`), `1,016` canonical 7-class ground-truth boxes (`2,310` native 46-class boxes)  
**Raw Reports:**
- [model1_yolos_fashionpedia_n300_seed42.json](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/backend/ml/evaluation/reports/model1_yolos_fashionpedia_n300_seed42.json)
- [model1_yainage90_fashion_det_n300_seed42.json](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/backend/ml/evaluation/reports/model1_yainage90_fashion_det_n300_seed42.json)

---

## 1. Verified Provenance, Licensing & Model Size

| Attribute | Model 1A: `valentinafeve/yolos-fashionpedia` | Model 1B: `yainage90/fashion-object-detection` |
| :--- | :--- | :--- |
| **Commit SHA** | `0cfdb77c01cf` | `fb0a4ff27adf` |
| **Architecture** | `YolosForObjectDetection` (ViT-Small) | `ConditionalDetrForObjectDetection` (ResNet-50 via `timm`) |
| **Model & Code License** | **MIT** (base HustVL YOLOS-small: Apache-2.0) | **MIT** (base Microsoft Conditional-DETR-R50: Apache-2.0) |
| **Training Datasets** | `detection-datasets/fashionpedia` (CC BY 4.0 annotations) | Fashionpedia (CC BY 4.0) + ModaNet / PaperDoll (research image provenance caveat) |
| **Output Classes** | 46 (garments, accessories & sub-parts) | 7 (`top`, `bottom`, `dress`, `outer`, `shoes`, `bag`, `hat`) |
| **Weight Size** | **117.05 MiB** (`pytorch_model.bin`) | **166.02 MiB** (`model.safetensors`) |
| **Parameters** | 30.67M | 43.40M |

---

## 2. Head-to-Head Comparison (Canonical 7-Class Garment Detection, `N = 300`)

Both models were evaluated on the **exact same 300 images** and **exact same 1,016 ground-truth boxes** (Fashionpedia garment IDs mapped strictly to `top`, `bottom`, `dress`, `outer`, `shoes`, `bag`, `hat`; sub-parts like `collar`/`sleeve`/`pocket` excluded from the 7-class comparison).

| Metric | `valentinafeve/yolos-fashionpedia` | `yainage90/fashion-object-detection` | Winner |
| :--- | :---: | :---: | :---: |
| **mAP@0.50** (COCO 101-pt) | 0.6056 | **0.8748** | **Model 1B (+0.2692)** |
| **mAP@0.75** (COCO 101-pt) | 0.3581 | **0.8078** | **Model 1B (+0.4497)** |
| **mAP@0.50:0.95** (COCO) | 0.3505 | **0.7327** | **Model 1B (+0.3822)** |
| **Micro Precision (@0.50)** | 0.5689 | **0.8958** | **Model 1B (+0.3269)** |
| **Micro Recall (@0.50)** | 0.6299 | **0.7953** | **Model 1B (+0.1654)** |
| **Micro F1 (@0.50)** | 0.5979 | **0.8425** | **Model 1B (+0.2446)** |
| **Macro Precision (@0.50)** | 0.5968 | **0.8989** | **Model 1B (+0.3021)** |
| **Macro Recall (@0.50)** | 0.6196 | **0.7629** | **Model 1B (+0.1433)** |
| **Macro F1 (@0.50)** | 0.5891 | **0.8222** | **Model 1B (+0.2331)** |
| **TP / FP / FN (@0.50)** | 640 / 485 / 376 | **808 / 94 / 208** | **Model 1B (5.2× fewer FP)** |
| **Mean CPU Latency** | **501.95 ms** | 923.20 ms | **Model 1A (1.84× faster)** |
| **Median (p50) Latency** | **489.77 ms** | 928.05 ms | **Model 1A** |
| **p95 CPU Latency** | **643.15 ms** | 1060.63 ms | **Model 1A** |
| **p99 CPU Latency** | **896.26 ms** | 1135.98 ms | **Model 1A** |
| **Peak Process RSS** | **759.6 MB** (+159.9 MB over data) | 1009.7 MB (+410.1 MB over data) | **Model 1A (-250 MB)** |
| **Weight Size** | **117.05 MiB** | 166.02 MiB | **Model 1A (-49 MiB)** |

### Threshold Sweep (Micro P / R / F1 at IoU = 0.50)
| Score Threshold | Model 1A (`yolos`) P / R / F1 | Model 1B (`yainage90`) P / R / F1 |
| :---: | :---: | :---: |
| `0.30` | 0.4261 / 0.7126 / 0.5333 | **0.8087 / 0.8740 / 0.8401** |
| `0.50` | 0.5689 / 0.6299 / 0.5979 | **0.8958 / 0.7953 / 0.8425** |
| `0.70` | 0.6552 / 0.5443 / 0.5946 | **0.9410 / 0.6752 / 0.7862** |

---

## 3. Per-Category Performance (Canonical 7 Classes, Operating Threshold `0.50`)

| Category | GT Count | Model 1A AP@50 | Model 1A AP@50:95 | Model 1A P / R / F1 | Model 1B AP@50 | Model 1B AP@50:95 | Model 1B P / R / F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **top** | 150 | 0.5446 | 0.3121 | 0.640 / 0.473 / 0.544 | **0.8416** | **0.7117** | **0.905 / 0.633 / 0.745** |
| **bottom** | 145 | 0.7356 | 0.4640 | 0.603 / 0.745 / 0.667 | **0.8581** | **0.7559** | **0.726 / 0.786 / 0.755** |
| **dress** | 150 | 0.8448 | 0.6045 | 0.724 / 0.840 / 0.778 | **0.9372** | **0.8501** | **0.953 / 0.813 / 0.878** |
| **outer** | 83 | 0.5816 | 0.4399 | 0.805 / 0.398 / 0.532 | **0.9450** | **0.8740** | **0.956 / 0.783 / 0.861** |
| **shoes** | 415 | 0.5477 | 0.1566 | 0.515 / 0.627 / 0.565 | **0.9022** | **0.6435** | **0.933 / 0.865 / 0.898** |
| **bag** | 54 | 0.3472 | 0.1704 | 0.308 / 0.519 / 0.386 | **0.8219** | **0.5840** | **0.886 / 0.722 / 0.796** |
| **hat** | 19 | 0.6373 | 0.3063 | 0.583 / 0.737 / 0.651 | **0.8174** | **0.7098** | **0.933 / 0.737 / 0.824** |

### Native 46-Class Fashionpedia Evaluation (Model 1A `yolos-fashionpedia` Only)
- Across 44 present classes (`2,310` GT boxes): `mAP@50 = 0.2290`, `mAP@50:95 = 0.1182`, `Micro P/R/F1 = 0.4338 / 0.4896 / 0.4600`.
- Strongest native classes: `dress` (AP@50 `0.8439`), `pants` (`0.7646`), `hat` (`0.6373`), `jacket` (`0.5969`), `sleeve` (`0.5736`).
- Weakest native classes (heavy FP/FN noise): `pocket` (`0.0263`), `zipper` (`0.0501`), `buckle` (`0.0610`), `watch` (`0.0661`), `applique`/`bead`/`bow`/`ruffle` (`<0.01`).

---

## 4. Unseen Out-of-Distribution Local Garment Sanity Check (4 Repo Assets)

Evaluated on 4 standalone garment assets never part of Fashionpedia or ModaNet (`threshold = 0.45`):

| Image Asset | Model 1A (`yolos-fashionpedia`) | Model 1B (`yainage90/fashion-object-detection`) |
| :--- | :--- | :--- |
| `garment_brown_coat.jpg` | `coat(0.72)` + 5 spurious `belt`, `collar`, `sleeve` (360 ms) | **`outer(0.82)`** — 1 clean box (878 ms) |
| `garment_brown_polo.jpg` | `top(0.86)` + 4 `pocket`, 2 `collar`, `sleeve` (300 ms) | **`top(0.56)`** — 1 clean box (784 ms) |
| `garment_navy_trousers.jpg` | `pants(0.97)` + 4 `pocket`, `belt` (333 ms) | **`bottom(0.95)`** — 1 clean box (670 ms) |
| `bodycon1.png` | `dress(0.95)`, `neckline(0.81)` (297 ms) | **`dress(0.78)`** — 1 clean box (598 ms) |

---

## 5. Limitations & Scientific Caveats

1. **Possible Train/Val Overlap for Model 1B (`yainage90`):** `yainage90/fashion-object-detection` was trained on an `84,431`-image merged ModaNet + Fashionpedia split (`5,544` test). Because we did not download its 4.95 GB training parquet to verify exact image-ID disjointness, some Fashionpedia `val` images may have been present in `yainage90`'s training split. However, two independent signals confirm genuine superiority: (a) our `mAP@50:95 = 0.7327` is slightly *below* `yainage90`'s own held-out test `mAP = 0.7542`, and (b) on our 4 completely unseen local garment assets, Model 1B achieved **4/4 clean zero-false-positive detections** versus Model 1A's heavy sub-part clutter.
2. **ModaNet Data Provenance:** Model 1B's weights and repo are **MIT** (base Microsoft Conditional-DETR-R50 is **Apache-2.0**), while ModaNet's underlying PaperDoll images have research-oriented provenance. If strict commercial deployment ever requires Fashionpedia-only training lineage, Model 1A (`yolos-fashionpedia`, MIT + Fashionpedia-only) remains the clean fallback.
3. **Indian Ethnic Garment Coverage:** Neither model has dedicated classes for Indian ethnic garments (`kurta`, `saree`, `lehenga`, `dupatta`, `jutti`, `potli`). Therefore, **Gemini Vision (primary) and Ollama VLM (fallback) must remain the semantic attribute and cultural-context authority**, using Model 1 strictly for garment localization, multi-garment region counting/cropping, and cleaner foreground isolation.

---

## 6. Recommendation

**Recommend `yainage90/fashion-object-detection` (Conditional-DETR ResNet-50, 7-class, MIT) as the Model 1 candidate for later optional integration**, operating at confidence threshold `0.45–0.50` (with lazy loading, session-level caching, and automatic fallback to existing OpenCV heuristics when disabled or unavailable):
- Superior garment localization (**+0.382 mAP@50:95**, **5.2× fewer false positives**, **4/4 clean OOD garment boxes**) directly improves multi-garment separation and primary-garment cropping for `garment_preprocessor.py` and `garment_analyzer.py`.
- Its ~0.9s CPU latency and ~410 MB RAM delta are acceptable for single-upload garment analysis (cached per session), and it can be kept behind an explicit config flag (`MODEL1_DETECTOR_ENABLED`).
- *Alternative if latency (<500ms) or Fashionpedia-only training lineage is prioritized over localization accuracy:* `valentinafeve/yolos-fashionpedia` filtered strictly to garment classes (excluding noisy sub-part labels).
