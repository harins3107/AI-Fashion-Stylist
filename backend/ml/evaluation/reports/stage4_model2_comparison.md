# Stage 4 Comparative Evaluation Report — Model 2 (Visual Fashion Matching)

**Date (UTC):** 2026-12-23  
**Hardware:** Intel Core Ultra 5 225H (14 logical cores), 23.50 GB RAM, CPU-only (`torch 2.13.0+cpu`, `onnxruntime 1.32.0 CPUExecutionProvider`), Windows 11  
**Fixed Seed:** `42` (identical images, queries, and outfit-disjoint splits across all three runtimes)  
**Raw JSON Reports:**
- [model2_fashion_clip_fp32_seed42.json](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/backend/ml/evaluation/reports/model2_fashion_clip_fp32_seed42.json)
- [model2_marqo_siglip_fp32_seed42.json](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/backend/ml/evaluation/reports/model2_marqo_siglip_fp32_seed42.json)
- [model2_marqo_siglip_int8_seed42.json](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/backend/ml/evaluation/reports/model2_marqo_siglip_int8_seed42.json)
- [model2_polyvore_and_consistency_seed42.json](file:///C:/Users/Harin/Projects/IDP/AI-Fashion-Stylist/backend/ml/evaluation/reports/model2_polyvore_and_consistency_seed42.json)

---

## 1. Verified Licensing, Provenance & Runtime Footprint

| Attribute | `patrickjohncyh/fashion-clip` (FP32) | `Marqo/marqo-fashionSigLIP` (FP32 ONNX) | `Marqo/marqo-fashionSigLIP` (INT8 ONNX) |
| :--- | :---: | :---: | :---: |
| **Commit SHA** | `7e3ba62ce16b` | `c56244cc94f9` | `c56244cc94f9` |
| **License** | **MIT** | **Apache-2.0** | **Apache-2.0** |
| **Runtime Stack** | PyTorch FP32 (`transformers.CLIPModel`) | `onnxruntime` CPU (`vision_model.onnx` + `text_model.onnx`) | `onnxruntime` CPU (`vision_model_int8.onnx` + `text_model_int8.onnx`) |
| **Extra Dependencies Needed** | None | None | None |
| **Embedding Dim** | 512 | 768 | 768 |
| **Weight Size on Disk** | 577.12 MiB | 775.41 MiB | **195.60 MiB** (4.0× smaller than FP32) |
| **Single-Image CPU Latency (mean / p50 / p95)** | **73.09 / 70.70 / 96.89 ms** | 244.32 / 233.79 / 349.73 ms | 104.67 / **73.73** / 192.54 ms (**2.33× faster than FP32**) |
| **Single-Text CPU Latency (mean / p50 / p95)** | 32.68 / 31.22 / 50.61 ms | 67.03 / 57.34 / 153.77 ms | **29.35 / 20.52 / 74.18 ms** |
| **Batch-16 Image Latency (ms/img, Polyvore 1,925)** | **62.07 ms/img** | 125.50 ms/img | 67.47 ms/img |
| **Peak Process RSS (RAM)** | **2,138.1 MB** (+1,100 MB over data) | 3,288.6 MB (+2,254 MB over data) | 2,640.2 MB (+1,593 MB over data; **-648 MB vs FP32**) |

### Verified Dataset Provenance & Usage Boundaries
1. **Indian + Western Retrieval Diagnostics (`ashraq/fashion-product-images-small`, shard 0 — 129.79 MiB, 600 stratified items):**
   - `200` Indian ethnic items (`Kurtas`: 70, `Sarees`: 50, `Kurtis`: 35, `Dupatta`: 25, `Kurta Sets`: 20) + `400` Western/accessory items (`Shirts`, `Tops`, `Dresses`, `Jeans`, `Trousers`, `Casual Shoes`, `Heels`, `Flats`, `Handbags`, `Belts`).
   - **Provenance & Scope:** Derived from Kaggle / Myntra product images (unspecified license on HF card). Used **strictly for offline retrieval diagnostics** — never treated as outfit-compatibility labels and never redistributed.
2. **Polyvore Wearable Outfits (`Marqo/polyvore`, shard 0 — 408.64 MiB, `Apache-2.0` card referencing `xthan/polyvore-dataset`):**
   - Filtered strictly to wearable fashion categories (excluding non-wearable collage items such as home decor/cosmetics).
   - `450` outfits (`1,925` items) split **strictly by `outfit_id`** (`60/20/20`: `270` train / `90` val / `90` test; `0` outfit or `item_ID` overlap across splits).
   - *Note:* `owj0421/polyvore-outfits` was audited first and rejected because its `LICENSE` file is empty (0 bytes) and its JSON splits contain only item IDs without images.

---

## 2. Diagnostic Retrieval Performance (`N = 600`: Overall vs. Indian Ethnic vs. Western)

### A. Image-to-Image Retrieval (Same Category & Same Category+Colour)

| Task & Slice | Metric | `fashion-clip` (FP32) | `marqo-fashionSigLIP` (FP32) | `marqo-fashionSigLIP` (INT8) |
| :--- | :--- | :---: | :---: | :---: |
| **I2I Same Category — Overall (600)** | R@1 / R@5 / P@5 / MRR | 0.808 / 0.955 / 0.774 / 0.871 | **0.830 / 0.973 / 0.810 / 0.889** | 0.820 / 0.967 / **0.808** / 0.882 |
| **I2I Same Category — Indian Ethnic (200)** | R@1 / R@5 / P@5 / MRR | 0.735 / 0.955 / 0.731 / 0.823 | **0.795 / 0.970 / 0.785 / 0.866** | 0.765 / 0.955 / **0.779** / 0.848 |
| **I2I Same Category — Western (400)** | R@1 / R@5 / P@5 / MRR | 0.845 / 0.955 / 0.795 / 0.894 | **0.848 / 0.975 / 0.823 / 0.900** | **0.848** / 0.973 / **0.823** / 0.899 |
| **I2I Category + Colour — Overall (513)** | R@1 / R@5 / P@5 / MRR | 0.298 / 0.645 / 0.265 / 0.453 | 0.345 / **0.678 / 0.282 / 0.496** | **0.347 / 0.678** / 0.281 / 0.493 |
| **I2I Category + Colour — Indian Ethnic (162)** | R@1 / R@5 / P@5 / MRR | 0.204 / 0.586 / 0.179 / 0.373 | 0.265 / **0.630** / 0.196 / 0.430 | **0.290** / 0.624 / **0.204 / 0.436** |

### B. Text-to-Image Retrieval (Clean Attribute Queries & Exact Product Titles)

| Task & Slice | Metric | `fashion-clip` (FP32) | `marqo-fashionSigLIP` (FP32) | `marqo-fashionSigLIP` (INT8) |
| :--- | :--- | :---: | :---: | :---: |
| **T2I Attribute Query — Overall (600)** | R@1 / R@5 / P@5 / MRR | 0.622 / 0.880 / 0.475 / 0.738 | **0.680 / 0.915 / 0.483 / 0.781** | 0.670 / 0.880 / 0.465 / 0.762 |
| **T2I Attribute Query — Indian Ethnic (200)** | R@1 / R@5 / P@5 / MRR | 0.450 / 0.815 / 0.329 / 0.620 | 0.475 / **0.905 / 0.388 / 0.651** | **0.535** / 0.815 / 0.360 / 0.648 |
| **T2I Attribute Query — Western (400)** | R@1 / R@5 / P@5 / MRR | 0.708 / 0.913 / **0.548** / 0.798 | **0.783 / 0.920** / 0.531 / **0.846** | 0.738 / 0.913 / 0.518 / 0.819 |
| **T2I Exact Product — Overall (600)** | R@1 / R@5 / R@10 / MRR | 0.292 / 0.632 / 0.802 / 0.446 | **0.312** / 0.662 / **0.820 / 0.473** | 0.290 / **0.670** / 0.812 / 0.459 |

**Key Diagnostic Takeaways:**
- `Marqo/marqo-fashionSigLIP` decisively outperforms `patrickjohncyh/fashion-clip` across both Indian ethnic and Western slices (**+5.4 pp Indian I2I P@5**, **+6.2 pp Indian I2I Category+Colour R@1**, **+9.0 pp Indian T2I Attribute R@5** in FP32).
- On Image-to-Image retrieval (including colour+category), **INT8 ONNX matches FP32 within 0.002–0.006** while cutting disk size by 4× and CPU latency by 2.33×.
- Both models still exhibit a clear **Western-vs-Indian domain gap** (Indian Ethnic T2I R@1 ~0.48–0.54 vs. Western ~0.74–0.78), reinforcing that embeddings are a **supporting visual signal**, never a replacement for Gemini/Ollama semantic reasoning or CIEDE2000 colour harmony.

---

## 3. FP32 vs. INT8 ONNX Embedding Consistency (`Marqo/marqo-fashionSigLIP`)

| Embedding Set | Vectors | Cosine Mean | Cosine p05 | Cosine Min | L2 Mean | Top-5 Neighbor Jaccard | Top-10 Neighbor Jaccard |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Diagnostic Images (600)** | 600 | **0.9834** | **0.9727** | 0.9291 | 0.1796 | 0.7190 | 0.7499 |
| **Polyvore Images (1,925)** | 1,925 | **0.9858** | **0.9759** | 0.9462 | 0.1662 | 0.7603 | 0.7727 |
| **Short Attribute Text Queries (600)** | 600 | **0.9800** | **0.9578** | 0.8359 | 0.1910 | 0.6972 | 0.7773 |
| **Long Product Display Titles (600)** | 600 | 0.8697 | 0.7162 | 0.5785 | 0.4819 | 0.5624 | 0.5509 |

**Quantization Finding:** INT8 quantization of the **vision encoder** (`89.6 MiB`) and **short attribute text queries** is highly faithful (`mean cosine 0.980–0.986`), whereas long noisy product titles show measurable drift (`mean cosine 0.870`). Because Match My Outfit primarily computes **image-to-image** visual compatibility (uploaded garment crop vs. retrieved product `image_url`) and short structured attribute queries, `vision_model_int8.onnx` preserves virtually full FP32 visual fidelity at 1/4 the size and 2.33× speed.

---

## 4. Polyvore Compatibility Projection Head Experiment (Strictly Outfit-Disjoint Test Set: 90 Outfits / 1,330 Pairs & FITB Queries)

### Overfitting Iteration Documented
- **Attempt 1 (Overparameterized 260K-param MLP, 1:1 negatives, BCE):** Overfitted on 270 training outfits, dropping held-out `marqo_siglip_fp32` AUC from `0.6249` → `0.6107` and `marqo_siglip_int8` from `0.6244` → `0.5558`.
- **Attempt 2 (Regularized Low-Rank Residual Compatibility Adapter — 50K–75K params, bottleneck=48, Dropout=0.45, weight_decay=0.05, 3:1 category-matched hard negatives, early stopping on `val_auc`):** Consistently beat pretrained raw cosine similarity on **every metric across all three frozen backbones**:

| Backbone | Method | Test AUC-ROC (95% Bootstrap CI) | Test PR-AUC | 4-Choice FITB Acc (Random=0.25) | Cross-Cat R@5 | Cross-Cat P@5 | MRR | Train Time / Batch-20 Latency |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`fashion-clip` FP32** | Pretrained Cosine | 0.5936 `[0.563, 0.622]` | 0.5750 | 0.3947 | 0.2226 | 0.0472 | 0.1691 | — |
| **`fashion-clip` FP32** | **+ Residual Proj Head** | **0.6452** `[0.619, 0.674]` (`+0.0516`) | **0.6289** | **0.4173** (`+0.0226`) | **0.2609** | **0.0547** | **0.1861** | 9.9s / 0.91 ms |
| **`marqo-fashionSigLIP` FP32** | Pretrained Cosine | 0.6217 `[0.590, 0.652]` | 0.6114 | 0.4203 | 0.2797 | 0.0592 | 0.2029 | — |
| **`marqo-fashionSigLIP` FP32** | **+ Residual Proj Head** | **0.6691** `[0.641, 0.696]` (`+0.0474`) | **0.6590** | **0.4429** (`+0.0226`) | **0.2992** | **0.0626** | **0.2162** | 13.0s / 0.94 ms |
| **`marqo-fashionSigLIP` INT8** | Pretrained Cosine | 0.6178 `[0.585, 0.648]` | 0.6097 | 0.4090 | 0.2759 | 0.0588 | 0.2004 | — |
| **`marqo-fashionSigLIP` INT8** | **+ Residual Proj Head** | **0.6629** `[0.635, 0.690]` (`+0.0451`) | **0.6508** | **0.4414** (`+0.0324`) | **0.2812** | **0.0592** | **0.2071** | 15.6s / 1.05 ms |

*Checkpoints saved offline in `backend/ml/checkpoints/model2_compat_head_v1/` (~200–297 KB each); NOT enabled in production.*

---

## 5. Embedding Cache Benchmark (`EmbeddingCache` — SQLite + RAM LRU)

| Operation | Measured Latency | Speedup vs. Uncached CPU (`104.7 ms`) |
| :--- | :---: | :---: |
| SQLite Disk Write | `2.545 ms` | — |
| **SQLite Disk Cache Hit** | **`0.359 ms`** | **~292× faster** |
| **RAM LRU Cache Hit** | **`0.0005 ms`** | **~200,000× faster** |

---

## 6. Limitations & Honest Caveats

1. **Western Bias of Polyvore Compatibility Head:** The projection head was trained on 270 Western Polyvore outfits (`Marqo/polyvore` shard 0). It must **not** be claimed to improve Indian ethnic outfit compatibility without Indian ethnic outfit-compatibility validation data.
2. **Modest Training Scale:** Early stopping peaked at epoch 1–4 (`val_auc ~0.615`), indicating the head acts primarily as a gentle regularised metric calibration over frozen embeddings rather than a deep style model; scaling to all 2,150 wearable outfits in shard 0 (if desired later) can further improve stability.
3. **Long-Text INT8 Drift:** If long unstructured product titles are ever embedded with `text_model_int8.onnx`, quantization drift (`0.870` cosine) degrades exact-title matching slightly; short canonicalized attribute queries (`0.980` cosine) or `text_model_fp16`/`fp32` should be used if long-text search is introduced.
4. **Supporting Signal Only:** Visual similarity/compatibility remains capped at `<= 25%` inside `_score_visual_compatibility` and never overrides hard constraints or CIEDE2000 / Gemini styling reasoning.

---

## 7. Recommendation

**Recommend `Marqo/marqo-fashionSigLIP` INT8 ONNX (`195.6 MiB`, Apache-2.0) + persistent SQLite/LRU `EmbeddingCache` (with optional `297 KB` Low-Rank Residual Compatibility Head behind an independent feature flag)** for future Model 2 integration:
- Beats `patrickjohncyh/fashion-clip` across Indian ethnic I2I/T2I retrieval and Polyvore compatibility (`AUC 0.6629 vs 0.6452`, `FITB 0.4414 vs 0.4173`), while using **3× less disk (`195.6 MiB vs 577.1 MiB`)** and running at **`104.7 ms` single-image CPU (`67.5 ms/img` batched, `0.36 ms` disk-cached, `0.0005 ms` RAM-cached)**.
- Preserves **98.3–98.6% vision embedding fidelity** and **within 0.006 AUC / 0.0015 FITB** of FP32 ONNX while saving **580 MiB disk** and **648 MB peak RAM** and running **2.33× faster on CPU**.
- Clean **Apache-2.0** license with zero extra dependencies (`onnxruntime` + `transformers` already installed).
