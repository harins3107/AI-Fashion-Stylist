"""
AESTHÉRA Vision Layer v2 (`backend/aesthera/vision.py`).

Combines:
1. Hugging Face SegFormer-B2 (`mattmdjaga/segformer_b2_clothes`) for multi-garment segmentation
2. Hugging Face Marqo-FashionSigLIP (`Marqo/marqo-fashionSigLIP`, INT8 ONNX CPU) for 768-d embeddings
3. Kaggle-trained `AESTHERAFashionAdapter v2` (`backend/models/aesthera_fashion_adapter.pt`):
   - 17 fine-grained Indian + Western categories (separating `blouse_top`, `tshirt`, `shirt`, `sweater_knit`, `outerwear`, etc.)
   - Supervised Pattern Head (`solid`, `striped`, `checked`, `printed_floral`) eliminating zero-shot `"checked"` hallucinations
   - 256-d Supervised Contrastive Style Embedding (`style_embed`) for sharp visual style verification
   - Gender, Usage/Formality & Indian-wear probability heads
4. Upgraded CIELAB K-Means colour extraction returning `(colour_name, colour_hex, lab_vector)` for
   perceptual `ΔE` colour verification on live shopping-site product thumbnails.
"""

from __future__ import annotations

import base64
import io
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image

from backend.aesthera.model import (
    AESTHERA_CATEGORIES,
    AESTHERA_GENDERS,
    AESTHERA_PATTERNS,
    AESTHERA_USAGES,
    AESTHERAFashionAdapter,
    INDIAN_ETHNIC_CATEGORIES,
)
from backend.ml.inference.embedding_cache import EmbeddingCache, hash_bytes, hash_text

logger = logging.getLogger("ai_fashion_stylist.aesthera.vision")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

SEGFORMER_REPO_ID = "mattmdjaga/segformer_b2_clothes"
SIGLIP_REPO_ID = "Marqo/marqo-fashionSigLIP"
SIGLIP_CACHE_VERSION = "aesthera_siglip_int8_v1"

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
ADAPTER_CKPT_PATH = PROJECT_ROOT / "backend" / "models" / "aesthera_fashion_adapter.pt"

SEGFORMER_PARTS: Dict[str, List[int]] = {
    "top": [4],
    "skirt": [5],
    "trousers": [6],
    "dress": [7],
    "shoes": [9, 10],
    "bag": [16],
    "scarf": [17],
}

# Zero-shot aesthetic tag vocabularies (fit, fabric, mood — pattern is now supervised by v2 Adapter!)
AESTHERA_TAGS: Dict[str, List[str]] = {
    "fit": ["oversized", "relaxed", "regular", "slim", "tailored"],
    "fabric": ["cotton", "silk", "satin", "linen", "denim", "knit", "leather", "georgette", "crepe"],
    "mood": ["minimalist", "formal", "classy", "streetwear", "vintage", "festive", "bohemian", "casual"],
}

NAMED_FASHION_COLORS_RGB: Dict[str, Tuple[int, int, int]] = {
    "black": (20, 20, 22),
    "charcoal": (60, 62, 68),
    "white": (244, 243, 240),
    "ivory": (242, 236, 222),
    "grey": (136, 138, 142),
    "beige": (212, 192, 162),
    "camel": (184, 142, 92),
    "brown": (94, 56, 36),
    "burgundy": (96, 22, 38),
    "maroon": (128, 22, 34),
    "plum": (88, 36, 74),
    "red": (186, 34, 44),
    "terracotta": (188, 92, 62),
    "pink": (226, 146, 170),
    "coral": (228, 112, 96),
    "orange": (224, 118, 42),
    "mustard": (204, 162, 48),
    "yellow": (232, 204, 62),
    "olive": (108, 114, 62),
    "green": (40, 108, 66),
    "emerald": (24, 106, 82),
    "teal": (34, 118, 128),
    "blue": (56, 102, 172),
    "navy": (26, 38, 82),
    "lavender": (176, 158, 208),
    "purple": (108, 58, 138),
    "gold": (202, 166, 78),
}

_ACHROMATIC_COLOR_NAMES = frozenset({"black", "charcoal", "grey", "white"})


def _rgb_to_lab_array(rgb_arr: np.ndarray) -> np.ndarray:
    reshaped = np.clip(rgb_arr, 0, 255).astype(np.uint8).reshape(-1, 1, 3)
    lab = cv2.cvtColor(reshaped, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
    return lab


_COLOR_NAMES = list(NAMED_FASHION_COLORS_RGB.keys())
_COLOR_RGBS = np.array([NAMED_FASHION_COLORS_RGB[n] for n in _COLOR_NAMES], dtype=np.uint8)
_COLOR_LABS = _rgb_to_lab_array(_COLOR_RGBS)
_ACHROMATIC_MASK = np.array([n in _ACHROMATIC_COLOR_NAMES for n in _COLOR_NAMES], dtype=bool)


def extract_dominant_colour_lab(
    pixels_rgb: np.ndarray,
    *,
    ignore_white_bg: bool = False,
) -> Tuple[str, str, List[float]]:
    """
    Chroma-aware CIELAB K-Means dominant colour extraction returning `(color_name, hex_code, lab_center)`.

    Critical burgundy/navy/brown fix:
    In OpenCV 8-bit CIELAB (`a*, b*` centered at 128), dark chromatic garments such as burgundy,
    wine, maroon, dark navy, or chocolate brown have low `L*` and can falsely fall closest to
    achromatic `black` under raw Euclidean distance. We compute perceptual chroma
    `C* = sqrt((a* - 128)^2 + (b* - 128)^2)`:
      - When `C* >= 9.5` (visible chromatic hue), achromatic colours (`black`, `charcoal`, `grey`, `white`)
        are excluded and chromatic axes are weighted 1.5x so burgundy is NEVER misclassified as black!
      - Also checks whether a dark garment has a strong chromatic sub-cluster (e.g., shadowed burgundy
        folds where 35%+ of pixels are visibly wine/burgundy while deep shadows are dark).
    """
    if pixels_rgb is None or len(pixels_rgb) == 0:
        return "neutral", "#8A827A", [130.0, 128.0, 128.0]

    pts = pixels_rgb.reshape(-1, 3).astype(np.uint8)
    if ignore_white_bg:
        non_white = pts[~((pts[:, 0] > 238) & (pts[:, 1] > 238) & (pts[:, 2] > 238))]
        if len(non_white) >= 50:
            pts = non_white

    if len(pts) > 2500:
        step = max(1, len(pts) // 2500)
        pts = pts[::step]

    lab_pts = _rgb_to_lab_array(pts)
    k = min(3, len(lab_pts))
    if k >= 2 and len(lab_pts) >= 24:
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 15, 1.0)
        _, labels, centers = cv2.kmeans(lab_pts, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
        flat_labels = labels.flatten()
        counts = np.bincount(flat_labels, minlength=k)
        total = max(int(counts.sum()), 1)

        # Prefer a substantial chromatic cluster (>= 28% area, C* >= 12) over pure shadow-black clusters!
        best_idx = int(np.argmax(counts))
        best_chroma = float(np.hypot(centers[best_idx][1] - 128.0, centers[best_idx][2] - 128.0))
        if best_chroma < 9.5 and centers[best_idx][0] < 75.0:
            for ci in range(k):
                if ci == best_idx:
                    continue
                c_share = counts[ci] / total
                c_chroma = float(np.hypot(centers[ci][1] - 128.0, centers[ci][2] - 128.0))
                if c_share >= 0.28 and c_chroma >= 12.0:
                    best_idx = ci
                    break

        dom_lab = centers[best_idx]
        cluster_rgb = np.median(pts[flat_labels == best_idx], axis=0).astype(int)
    else:
        dom_lab = np.median(lab_pts, axis=0)
        cluster_rgb = np.median(pts, axis=0).astype(int)

    chroma = float(np.hypot(dom_lab[1] - 128.0, dom_lab[2] - 128.0))
    diff = _COLOR_LABS - dom_lab.reshape(1, 3)
    # Weight chromatic axes (a*, b*) stronger so hue dominates lightness on dark shades
    dists = np.sqrt(diff[:, 0] ** 2 + (1.5 * diff[:, 1]) ** 2 + (1.5 * diff[:, 2]) ** 2)

    if chroma >= 9.5:
        # Never classify visibly chromatic burgundy/navy/brown/emerald as black/grey/white!
        dists = np.where(_ACHROMATIC_MASK, 1e6, dists)
    elif chroma < 5.0 and dom_lab[0] < 48.0:
        # Pure neutral very dark garment -> true black
        pass

    color_name = _COLOR_NAMES[int(np.argmin(dists))]
    hex_code = "#{:02X}{:02X}{:02X}".format(
        int(np.clip(cluster_rgb[0], 0, 255)),
        int(np.clip(cluster_rgb[1], 0, 255)),
        int(np.clip(cluster_rgb[2], 0, 255)),
    )
    return color_name, hex_code, [round(float(dom_lab[0]), 2), round(float(dom_lab[1]), 2), round(float(dom_lab[2]), 2)]


def extract_thumbnail_garment_colour(img: Image.Image) -> Tuple[str, str, List[float]]:
    """Measure the real garment colour of a shopping-site product thumbnail (center crop + studio bg filter)."""
    rgb = img.convert("RGB")
    w, h = rgb.size
    # Center 60% vertical x 56% horizontal focuses on the garment torso rather than edges/backgrounds
    crop = rgb.crop((int(w * 0.22), int(h * 0.18), int(w * 0.78), int(h * 0.80)))
    return extract_dominant_colour_lab(np.array(crop), ignore_white_bg=True)


def compute_lab_distance(lab_a: List[float], lab_b: List[float]) -> float:
    """Compute perceptual Euclidean distance in OpenCV CIELAB space (0 = identical, >45 = clearly different colour)."""
    a = np.asarray(lab_a, dtype=np.float32)
    b = np.asarray(lab_b, dtype=np.float32)
    # Weight chromatic axes (a*, b*) slightly stronger so red vs black/navy is punished sharply
    diff = a - b
    return float(np.sqrt(diff[0] ** 2 + (1.35 * diff[1]) ** 2 + (1.35 * diff[2]) ** 2))


def _pil_to_jpeg_data_url(img: Image.Image, max_dim: int = 384, quality: int = 84) -> str:
    thumb = img.convert("RGB").copy()
    thumb.thumbnail((max_dim, max_dim))
    buf = io.BytesIO()
    thumb.save(buf, format="JPEG", quality=quality)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _l2_norm(v: np.ndarray) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float32)
    if arr.ndim == 1:
        return arr / max(float(np.linalg.norm(arr)), 1e-12)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, 1e-12)


class AESTHERAVisionEngine:
    """Thread-safe lazy singleton hosting SegFormer-B2, Marqo-FashionSigLIP ONNX, and Kaggle Adapter v2."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._seg_proc: Any = None
        self._seg_model: Any = None
        self._siglip_vision: Any = None
        self._siglip_text: Any = None
        self._siglip_img_proc: Any = None
        self._siglip_tok: Any = None
        self._adapter: Optional[AESTHERAFashionAdapter] = None
        self._adapter_meta: Dict[str, Any] = {}
        self._tag_text_embeds: Dict[str, np.ndarray] = {}
        self._cache = EmbeddingCache(db_path=PROJECT_ROOT / "backend" / "ml" / "checkpoints" / "embedding_cache.sqlite")
        self._load_errors: Dict[str, str] = {}

    def _ensure_siglip(self) -> bool:
        if self._siglip_vision is not None and self._siglip_text is not None:
            return True
        with self._lock:
            if self._siglip_vision is not None and self._siglip_text is not None:
                return True
            try:
                import onnxruntime as ort
                from huggingface_hub import hf_hub_download
                from transformers import AutoTokenizer, SiglipImageProcessor

                v_path = hf_hub_download(SIGLIP_REPO_ID, "onnx/vision_model_int8.onnx")
                t_path = hf_hub_download(SIGLIP_REPO_ID, "onnx/text_model_int8.onnx")
                self._siglip_img_proc = SiglipImageProcessor.from_pretrained(SIGLIP_REPO_ID)
                self._siglip_tok = AutoTokenizer.from_pretrained(SIGLIP_REPO_ID)

                opts = ort.SessionOptions()
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                opts.intra_op_num_threads = min(8, os.cpu_count() or 4)
                self._siglip_vision = ort.InferenceSession(
                    v_path, sess_options=opts, providers=["CPUExecutionProvider"]
                )
                self._siglip_text = ort.InferenceSession(
                    t_path, sess_options=opts, providers=["CPUExecutionProvider"]
                )
                self._load_errors.pop("siglip", None)
                return True
            except Exception as exc:
                self._load_errors["siglip"] = f"{type(exc).__name__}: {exc}"
                logger.warning("Failed to load Marqo-FashionSigLIP: %s", exc)
                return False

    def _ensure_segformer(self) -> bool:
        if self._seg_model is not None and self._seg_proc is not None:
            return True
        with self._lock:
            if self._seg_model is not None and self._seg_proc is not None:
                return True
            try:
                from transformers import AutoModelForSemanticSegmentation, SegformerImageProcessor

                self._seg_proc = SegformerImageProcessor.from_pretrained(SEGFORMER_REPO_ID)
                self._seg_model = AutoModelForSemanticSegmentation.from_pretrained(SEGFORMER_REPO_ID).eval()
                self._load_errors.pop("segformer", None)
                return True
            except Exception as exc:
                self._load_errors["segformer"] = f"{type(exc).__name__}: {exc}"
                logger.warning("Failed to load SegFormer-B2 clothes: %s", exc)
                return False

    def _ensure_adapter(self) -> bool:
        if self._adapter is not None:
            return True
        if not ADAPTER_CKPT_PATH.exists():
            self._load_errors["adapter"] = f"Trained adapter not found at {ADAPTER_CKPT_PATH}"
            return False
        with self._lock:
            if self._adapter is not None:
                return True
            try:
                ckpt = torch.load(ADAPTER_CKPT_PATH, map_location="cpu", weights_only=False)
                model = AESTHERAFashionAdapter(
                    embed_dim=int(ckpt.get("embed_dim", 768)),
                    hidden_dim=int(ckpt.get("hidden_dim", 512)),
                    style_dim=int(ckpt.get("style_dim", 256)),
                    dropout=float(ckpt.get("dropout", 0.25)),
                    num_categories=len(ckpt.get("categories", AESTHERA_CATEGORIES)),
                    num_patterns=len(ckpt.get("patterns", AESTHERA_PATTERNS)),
                    num_genders=len(ckpt.get("genders", AESTHERA_GENDERS)),
                    num_usages=len(ckpt.get("usages", AESTHERA_USAGES)),
                )
                model.load_state_dict(ckpt["state_dict"], strict=False)
                model.eval()
                self._adapter = model
                self._adapter_meta = {
                    "model_version": ckpt.get("model_version", "aesthera_fashion_adapter_v2"),
                    "backbone": ckpt.get("backbone", SIGLIP_REPO_ID),
                    "categories": list(ckpt.get("categories", AESTHERA_CATEGORIES)),
                    "patterns": list(ckpt.get("patterns", AESTHERA_PATTERNS)),
                    "genders": list(ckpt.get("genders", AESTHERA_GENDERS)),
                    "usages": list(ckpt.get("usages", AESTHERA_USAGES)),
                    "metrics": ckpt.get("metrics", {}),
                }
                self._load_errors.pop("adapter", None)
                return True
            except Exception as exc:
                self._load_errors["adapter"] = f"{type(exc).__name__}: {exc}"
                logger.warning("Failed to load AESTHERAFashionAdapter: %s", exc)
                return False

    def get_status(self) -> Dict[str, Any]:
        adapter_available = ADAPTER_CKPT_PATH.exists()
        adapter_metrics: Dict[str, Any] = {}
        if adapter_available:
            if self._adapter is None:
                self._ensure_adapter()
            adapter_metrics = self._adapter_meta.get("metrics", {})
        return {
            "segformer_model": SEGFORMER_REPO_ID,
            "segformer_loaded": self._seg_model is not None,
            "siglip_model": SIGLIP_REPO_ID,
            "siglip_loaded": self._siglip_vision is not None,
            "adapter_checkpoint": str(ADAPTER_CKPT_PATH.relative_to(PROJECT_ROOT)),
            "adapter_available": adapter_available,
            "adapter_loaded": self._adapter is not None,
            "adapter_version": self._adapter_meta.get("model_version", "aesthera_fashion_adapter_v2"),
            "adapter_metrics": adapter_metrics,
            "supported_categories": list(self._adapter_meta.get("categories", AESTHERA_CATEGORIES)),
            "indian_ethnic_categories": sorted(INDIAN_ETHNIC_CATEGORIES),
            "load_errors": dict(self._load_errors),
        }

    def embed_images(
        self,
        images: List[Image.Image],
        cache_keys: Optional[List[Optional[str]]] = None,
    ) -> Optional[np.ndarray]:
        if not images or not self._ensure_siglip():
            return None

        results: List[Optional[np.ndarray]] = [None] * len(images)
        to_encode_idx: List[int] = []
        to_encode_imgs: List[Image.Image] = []

        for idx, img in enumerate(images):
            ckey = cache_keys[idx] if cache_keys and idx < len(cache_keys) else None
            if ckey:
                hit = self._cache.get(SIGLIP_CACHE_VERSION, f"img:{ckey}")
                if hit is not None:
                    results[idx] = hit
                    continue
            to_encode_idx.append(idx)
            to_encode_imgs.append(img.convert("RGB"))

        if to_encode_imgs:
            v_in = self._siglip_vision.get_inputs()[0].name
            v_outs = [o.name for o in self._siglip_vision.get_outputs()]
            out_idx = next((i for i, n in enumerate(v_outs) if "embed" in n or "pooler" in n), 0)

            for start in range(0, len(to_encode_imgs), 16):
                batch_imgs = to_encode_imgs[start : start + 16]
                batch_indices = to_encode_idx[start : start + 16]
                proc = self._siglip_img_proc(images=batch_imgs, return_tensors="np")
                pv = proc["pixel_values"].astype(np.float32)
                raw = np.asarray(self._siglip_vision.run(None, {v_in: pv})[out_idx], dtype=np.float32)
                if raw.ndim == 3:
                    raw = raw.mean(axis=1)
                normed = _l2_norm(raw)
                for j, orig_idx in enumerate(batch_indices):
                    vec = normed[j]
                    results[orig_idx] = vec
                    ckey = cache_keys[orig_idx] if cache_keys and orig_idx < len(cache_keys) else None
                    if ckey:
                        self._cache.put(SIGLIP_CACHE_VERSION, f"img:{ckey}", vec)

        if any(r is None for r in results):
            return None
        return np.stack([r for r in results if r is not None], axis=0).astype(np.float32)

    def embed_texts(self, texts: List[str]) -> Optional[np.ndarray]:
        if not texts or not self._ensure_siglip():
            return None

        results: List[Optional[np.ndarray]] = [None] * len(texts)
        to_encode_idx: List[int] = []
        to_encode_txt: List[str] = []

        for idx, txt in enumerate(texts):
            ckey = hash_text(txt)
            hit = self._cache.get(SIGLIP_CACHE_VERSION, f"txt:{ckey}")
            if hit is not None:
                results[idx] = hit
            else:
                to_encode_idx.append(idx)
                to_encode_txt.append(txt)

        if to_encode_txt:
            t_in_names = [i.name for i in self._siglip_text.get_inputs()]
            t_outs = [o.name for o in self._siglip_text.get_outputs()]
            out_idx = next((i for i, n in enumerate(t_outs) if "embed" in n or "pooler" in n), 0)
            enc = self._siglip_tok(
                to_encode_txt, padding="max_length", truncation=True, max_length=64, return_tensors="np"
            )
            feed = {k: v.astype(np.int64) for k, v in enc.items() if k in t_in_names}
            raw = np.asarray(self._siglip_text.run(None, feed)[out_idx], dtype=np.float32)
            if raw.ndim == 3:
                raw = raw.mean(axis=1)
            normed = _l2_norm(raw)
            for j, orig_idx in enumerate(to_encode_idx):
                vec = normed[j]
                results[orig_idx] = vec
                self._cache.put(SIGLIP_CACHE_VERSION, f"txt:{hash_text(texts[orig_idx])}", vec)

        if any(r is None for r in results):
            return None
        return np.stack([r for r in results if r is not None], axis=0).astype(np.float32)

    def tag_aesthetic(self, image_vector: np.ndarray, *, pattern_override: Optional[str] = None) -> Dict[str, str]:
        """Zero-shot FashionSigLIP aesthetic tagging for fit/fabric/mood + supervised v2 pattern."""
        tags: Dict[str, str] = {}
        vec = _l2_norm(image_vector)
        for group, labels in AESTHERA_TAGS.items():
            if group not in self._tag_text_embeds:
                prompts = [f"a photo of {lbl} style fashion clothing" for lbl in labels]
                embs = self.embed_texts(prompts)
                if embs is None:
                    tags[group] = labels[0]
                    continue
                self._tag_text_embeds[group] = embs
            embs = self._tag_text_embeds[group]
            scores = embs @ vec
            tags[group] = labels[int(np.argmax(scores))]
        tags["pattern"] = pattern_override or "solid"
        return tags

    def predict_with_adapter(self, image_vector: np.ndarray) -> Optional[Dict[str, Any]]:
        """Run Kaggle-trained v2 multi-task + contrastive adapter over a 768-d FashionSigLIP vector."""
        if not self._ensure_adapter() or self._adapter is None:
            return None
        with torch.no_grad():
            x = torch.from_numpy(_l2_norm(image_vector)).unsqueeze(0)
            out = self._adapter(x)
            cat_probs = torch.softmax(out["category_logits"][0], dim=-1).numpy()
            pat_probs = torch.softmax(out["pattern_logits"][0], dim=-1).numpy()
            gen_probs = torch.softmax(out["gender_logits"][0], dim=-1).numpy()
            use_probs = torch.softmax(out["usage_logits"][0], dim=-1).numpy()
            ind_prob = float(torch.sigmoid(out["indian_wear_logit"][0]).item())
            style_vec = out["style_embed"][0].numpy().astype(np.float32)

        cats = self._adapter_meta.get("categories", AESTHERA_CATEGORIES)
        pats = self._adapter_meta.get("patterns", AESTHERA_PATTERNS)
        gens = self._adapter_meta.get("genders", AESTHERA_GENDERS)
        uses = self._adapter_meta.get("usages", AESTHERA_USAGES)

        cat_idx = int(np.argmax(cat_probs))
        pat_idx = int(np.argmax(pat_probs))
        gen_idx = int(np.argmax(gen_probs))
        use_idx = int(np.argmax(use_probs))

        # Only call a garment checked/striped/printed if supervised pattern confidence is clear; otherwise solid
        raw_pat = pats[pat_idx]
        pat_conf = float(pat_probs[pat_idx])
        resolved_pattern = raw_pat if (raw_pat == "solid" or pat_conf >= 0.62) else "solid"

        # Guard against misclassifying tailored formalwear / ethnic wear as "sports"
        # (fixes Kaggle Sports-class bias on dark minimalist blazers, trousers & blouses)
        resolved_cat = cats[cat_idx]
        resolved_usage = uses[use_idx]
        use_conf = float(use_probs[use_idx])
        non_sports_cats = {
            "outerwear", "shirt", "blouse_top", "trousers", "dress", "skirt",
            "heels_flats", "bag", "jewellery", "kurta", "saree", "dupatta", "kurta_set",
        }
        if resolved_usage == "sports" and (resolved_cat in non_sports_cats or use_conf < 0.85):
            # Pick highest non-sports usage class
            non_sports_probs = use_probs.copy()
            if "sports" in uses:
                non_sports_probs[uses.index("sports")] = -1.0
            resolved_usage = uses[int(np.argmax(non_sports_probs))]
            use_conf = float(use_probs[uses.index(resolved_usage)])

        top3_idx = np.argsort(cat_probs)[::-1][:3]
        return {
            "category": resolved_cat,
            "category_confidence": round(float(cat_probs[cat_idx]), 4),
            "top3_categories": [
                {"category": cats[int(i)], "confidence": round(float(cat_probs[int(i)]), 4)}
                for i in top3_idx
            ],
            "pattern": resolved_pattern,
            "pattern_confidence": round(pat_conf, 4),
            "gender": gens[gen_idx],
            "gender_confidence": round(float(gen_probs[gen_idx]), 4),
            "usage": resolved_usage,
            "usage_confidence": round(use_conf, 4),
            "indian_wear_probability": round(ind_prob, 4),
            "is_indian_wear": bool(ind_prob >= 0.55 or resolved_cat in INDIAN_ETHNIC_CATEGORIES),
            "_style_vector": style_vec,
        }

    def segment_and_analyze(self, image: Image.Image) -> Dict[str, Any]:
        """
        Full AESTHÉRA v2 vision pipeline:
        1. SegFormer-B2 clothes semantic segmentation -> individual garment crops
        2. CIELAB K-Means dominant colour, hex & LAB coordinates per garment
        3. Marqo-FashionSigLIP INT8 ONNX embedding per garment
        4. Kaggle-trained AESTHERAFashionAdapter v2 (17 fine-grained categories + supervised pattern + style vector)
        5. Zero-shot fit/fabric/mood aesthetic tags
        """
        t0 = time.perf_counter()
        rgb_img = image.convert("RGB").copy()
        rgb_img.thumbnail((896, 896))
        pixels = np.array(rgb_img)

        segmented_crops: List[Dict[str, Any]] = []
        segformer_used = False

        if self._ensure_segformer() and self._seg_model is not None and self._seg_proc is not None:
            try:
                with torch.inference_mode():
                    inputs = self._seg_proc(images=rgb_img, return_tensors="pt")
                    logits = self._seg_model(**inputs).logits
                    mask = (
                        torch.nn.functional.interpolate(
                            logits, size=rgb_img.size[::-1], mode="bilinear", align_corners=False
                        )
                        .argmax(1)[0]
                        .numpy()
                    )
                segformer_used = True
                for part_name, label_ids in SEGFORMER_PARTS.items():
                    m = np.isin(mask, label_ids)
                    area_ratio = float(m.mean())
                    if area_ratio < 0.006:
                        continue
                    ys, xs = np.where(m)
                    y1, y2 = int(ys.min()), int(ys.max()) + 1
                    x1, x2 = int(xs.min()), int(xs.max()) + 1
                    if (y2 - y1) < 20 or (x2 - x1) < 20:
                        continue
                    clean = np.where(m[..., None], pixels, 255).astype(np.uint8)
                    crop_img = Image.fromarray(clean[y1:y2, x1:x2])
                    color_name, color_hex, color_lab = extract_dominant_colour_lab(pixels[m])
                    segmented_crops.append(
                        {
                            "part": part_name,
                            "crop": crop_img,
                            "colour": color_name,
                            "colour_hex": color_hex,
                            "colour_lab": color_lab,
                            "area_ratio": round(area_ratio, 4),
                            "bbox": [x1, y1, x2, y2],
                        }
                    )
            except Exception as exc:
                logger.warning("SegFormer segmentation failed; falling back to full image: %s", exc)

        if not segmented_crops:
            color_name, color_hex, color_lab = extract_dominant_colour_lab(pixels)
            segmented_crops.append(
                {
                    "part": "outfit",
                    "crop": rgb_img,
                    "colour": color_name,
                    "colour_hex": color_hex,
                    "colour_lab": color_lab,
                    "area_ratio": 1.0,
                    "bbox": [0, 0, rgb_img.width, rgb_img.height],
                }
            )

        segmented_crops.sort(key=lambda item: item["area_ratio"], reverse=True)
        segmented_crops = segmented_crops[:5]

        crop_images = [item["crop"] for item in segmented_crops]
        crop_keys = []
        for ci in crop_images:
            b = io.BytesIO()
            ci.save(b, format="JPEG", quality=80)
            crop_keys.append(hash_bytes(b.getvalue()))

        vectors = self.embed_images(crop_images, cache_keys=crop_keys)

        analyzed_items: List[Dict[str, Any]] = []
        gender_votes: List[str] = []
        usage_votes: List[str] = []
        indian_detected = False

        for idx, item in enumerate(segmented_crops):
            vec = vectors[idx] if vectors is not None else np.zeros(768, dtype=np.float32)
            adapter_pred = self.predict_with_adapter(vec) if vectors is not None else None
            style_vec = adapter_pred.pop("_style_vector", None) if adapter_pred else None

            supervised_pattern = adapter_pred.get("pattern", "solid") if adapter_pred else "solid"
            tags = (
                self.tag_aesthetic(vec, pattern_override=supervised_pattern)
                if vectors is not None
                else {"fit": "regular", "fabric": "cotton", "pattern": "solid", "mood": "minimalist"}
            )

            raw_part = item["part"]
            resolved_category = raw_part
            indian_upgraded = False

            if adapter_pred:
                gender_votes.append(adapter_pred["gender"])
                usage_votes.append(adapter_pred["usage"])
                pred_cat = adapter_pred["category"]
                pred_conf = adapter_pred["category_confidence"]
                ind_prob = adapter_pred["indian_wear_probability"]

                # Upgrade generic SegFormer masks with Kaggle-trained Indian + fine-grained Tops/Bottoms labels
                if pred_cat in INDIAN_ETHNIC_CATEGORIES and (ind_prob >= 0.55 or pred_conf >= 0.45):
                    resolved_category = pred_cat
                    indian_upgraded = True
                    indian_detected = True
                elif raw_part == "outfit" and pred_conf >= 0.35:
                    resolved_category = pred_cat
                elif raw_part == "top" and pred_cat in ("blouse_top", "shirt", "tshirt", "sweater_knit", "outerwear") and pred_conf >= 0.42:
                    resolved_category = pred_cat
                elif raw_part == "trousers" and pred_cat in ("trousers", "jeans") and pred_conf >= 0.55:
                    resolved_category = pred_cat
                elif raw_part == "shoes" and pred_cat in ("heels_flats", "casual_shoes") and pred_conf >= 0.50:
                    resolved_category = pred_cat

            # Cross-check mood vs usage: tailored blazer/trousers/shirt with classy/minimalist/formal mood -> formal!
            mood_val = str(tags.get("mood") or "").lower()
            if (
                resolved_category in ("outerwear", "trousers", "shirt", "blouse_top", "heels_flats")
                and mood_val in ("formal", "classy", "minimalist", "elegant")
            ):
                if adapter_pred and adapter_pred.get("usage") == "sports":
                    adapter_pred["usage"] = "formal"
                usage_votes.append("formal")

            analyzed_items.append(
                {
                    "piece_id": f"piece_{idx + 1}",
                    "part": raw_part,
                    "category": resolved_category,
                    "colour": item["colour"],
                    "colour_hex": item["colour_hex"],
                    "colour_lab": item["colour_lab"],
                    "area_ratio": item["area_ratio"],
                    "tags": tags,
                    "adapter_prediction": adapter_pred,
                    "indian_wear_upgraded": indian_upgraded,
                    "crop_data_url": _pil_to_jpeg_data_url(item["crop"]),
                    "_vector": vec,
                    "_style_vector": style_vec,
                }
            )

        inferred_gender = max(set(gender_votes), key=gender_votes.count) if gender_votes else "women"
        if indian_detected:
            inferred_usage = "ethnic"
        elif any(
            it["category"] in ("outerwear", "trousers", "shirt")
            and (it.get("tags") or {}).get("mood") in ("formal", "classy", "minimalist", "elegant")
            for it in analyzed_items
        ):
            inferred_usage = "formal"
        elif usage_votes:
            non_sp = [u for u in usage_votes if u != "sports"]
            inferred_usage = max(set(non_sp), key=non_sp.count) if non_sp else "casual"
        else:
            inferred_usage = "casual"

        # Generate Human-in-the-Loop (HITL) suggestions for ambiguous colours, style & companion pieces
        hitl_suggestions: List[Dict[str, Any]] = []
        detected_cats = {it["category"] for it in analyzed_items}
        for it in analyzed_items:
            lab = it.get("colour_lab") or [50.0, 128.0, 128.0]
            a_shift = float(lab[1]) - 128.0
            b_shift = float(lab[2]) - 128.0
            if it["colour"] in ("black", "charcoal") and a_shift >= 4.0:
                hitl_suggestions.append(
                    {
                        "id": f"hitl_col_{it['piece_id']}",
                        "type": "colour_clarification",
                        "piece_id": it["piece_id"],
                        "title": f"Dark warm undertone on {it['category'].replace('_', ' ')}",
                        "message": f"Detected {it['colour']} ({it['colour_hex']}), which has a subtle warm/reddish undertone. Is this Burgundy or Wine?",
                        "suggested_colour": "burgundy",
                        "action_label": "Switch to Burgundy",
                    }
                )
            elif it["colour"] in ("black", "charcoal") and b_shift <= -4.5:
                hitl_suggestions.append(
                    {
                        "id": f"hitl_col_{it['piece_id']}",
                        "type": "colour_clarification",
                        "piece_id": it["piece_id"],
                        "title": f"Cool dark undertone on {it['category'].replace('_', ' ')}",
                        "message": f"Detected {it['colour']} ({it['colour_hex']}), which leans cool. Is this Navy Blue?",
                        "suggested_colour": "navy",
                        "action_label": "Switch to Navy Blue",
                    }
                )

        if not (detected_cats & {"heels_flats", "casual_shoes", "shoes"}):
            hitl_suggestions.append(
                {
                    "id": "hitl_add_footwear",
                    "type": "add_companion",
                    "target_category": "footwear",
                    "title": "Complete the outfit with Footwear",
                    "message": "Your inspiration didn't segment shoes. Add coordinated footwear directly into your 3 Outfit Routes.",
                    "action_label": "+ Add Footwear",
                }
            )
        if not (detected_cats & {"jewellery"}):
            hitl_suggestions.append(
                {
                    "id": "hitl_add_jewellery",
                    "type": "add_companion",
                    "target_category": "jewellery",
                    "title": "Elevate with Jewellery",
                    "message": (
                        "Add ethnic jhumkas, bangles, or statement earrings matched to your Indian festive palette."
                        if indian_detected
                        else "Add minimalist gold/silver earrings or delicate jewellery tailored to this look."
                    ),
                    "action_label": "+ Add Jewellery",
                }
            )
        if not (detected_cats & {"bag"}):
            hitl_suggestions.append(
                {
                    "id": "hitl_add_bags",
                    "type": "add_companion",
                    "target_category": "bags",
                    "title": "Pair with a Bag / Clutch",
                    "message": "Include a structured handbag or festive potli/clutch inside your 3 Outfit Routes.",
                    "action_label": "+ Add Bag / Clutch",
                }
            )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {
            "items": analyzed_items,
            "inferred_gender": inferred_gender,
            "inferred_usage": inferred_usage,
            "indian_wear_detected": indian_detected,
            "hitl_suggestions": hitl_suggestions,
            "models_used": {
                "segmenter": SEGFORMER_REPO_ID if segformer_used else "full_image_fallback",
                "backbone": SIGLIP_REPO_ID if vectors is not None else "unavailable",
                "adapter": (
                    self._adapter_meta.get("model_version", "aesthera_fashion_adapter_v3")
                    if self._adapter is not None
                    else "not_loaded"
                ),
            },
            "latency_ms": latency_ms,
        }


_VISION_ENGINE: Optional[AESTHERAVisionEngine] = None


def get_aesthera_vision_engine() -> AESTHERAVisionEngine:
    global _VISION_ENGINE
    if _VISION_ENGINE is None:
        _VISION_ENGINE = AESTHERAVisionEngine()
    return _VISION_ENGINE
