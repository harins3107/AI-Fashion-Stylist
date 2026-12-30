"""
Optional Lazy-Loaded Model 2 Visual Fashion Matcher (`Marqo/marqo-fashionSigLIP` INT8 ONNX).

Safeguards:
- Disabled by default (`ML_MODEL2_VISUAL_MATCHER_ENABLED=false`).
- Lazy-loaded on CPU via `onnxruntime` CPUExecutionProvider (zero CUDA, zero startup overhead).
- Backed by persistent SQLite + RAM LRU `EmbeddingCache` so images are never re-encoded.
- Optional Low-Rank Residual Compatibility Adapter (~75K params) is behind a SEPARATE
  feature flag (`ML_MODEL2_PROJECTION_HEAD_ENABLED=false`) and strictly restricted to
  `cultural_context in ("western", "universal")` until Indian ethnic compatibility data exists.
- Always falls back cleanly to deterministic scoring if disabled, unavailable, or RAM-constrained.
"""

from __future__ import annotations

import html
import logging
import os
import string
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
from PIL import Image

from backend.ml.inference.embedding_cache import EmbeddingCache, hash_bytes, hash_text
from backend.ml.inference.ml_feature_flags import get_ml_feature_flags
from backend.ml.resource_guard import capture_resource_snapshot

logger = logging.getLogger("ai_fashion_stylist.ml.visual_matcher")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

MODEL2_REPO_ID = "Marqo/marqo-fashionSigLIP"
MODEL2_VERSION = "marqo_fashionsiglip_int8_v1"
PROJECTION_HEAD_CKPT = Path(
    "backend/ml/checkpoints/model2_compat_head_v1/marqo_siglip_int8/compat_projection_head.pt"
)
_PUNCT_TRANS = str.maketrans("", "", string.punctuation)


def _l2_norm(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return (v / max(n, 1e-12)).astype(np.float32)


def _canonicalize_text(text: str) -> str:
    cleaned = html.unescape(html.unescape(str(text or "")))
    cleaned = cleaned.replace("_", " ").translate(_PUNCT_TRANS).lower()
    return " ".join(cleaned.split()).strip()


class OptionalVisualMatcher:
    """Lazy-loaded Marqo-FashionSigLIP INT8 ONNX encoder + EmbeddingCache + gated Western projection head."""

    def __init__(
        self,
        cache_path: str | Path = "backend/ml/checkpoints/embedding_cache.sqlite",
    ) -> None:
        self._lock = threading.Lock()
        self._cache = EmbeddingCache(db_path=cache_path)
        self._vision_sess: Any = None
        self._text_sess: Any = None
        self._image_processor: Any = None
        self._tokenizer: Any = None
        self._proj_head: Any = None
        self._proj_cat_map: Dict[str, int] = {}
        self._load_error: Optional[str] = None

    @property
    def is_loaded(self) -> bool:
        return self._vision_sess is not None and self._image_processor is not None

    def _ensure_loaded(self, min_ram_gb: float) -> bool:
        if self.is_loaded:
            return True
        with self._lock:
            if self.is_loaded:
                return True
            snap = capture_resource_snapshot()
            if snap.ram_available_gb < min_ram_gb:
                self._load_error = (
                    f"Insufficient RAM ({snap.ram_available_gb:.2f} GB < {min_ram_gb:.2f} GB); "
                    "falling back to deterministic visual scoring."
                )
                logger.warning(self._load_error)
                return False
            try:
                import onnxruntime as ort
                from huggingface_hub import hf_hub_download
                from transformers import AutoTokenizer, SiglipImageProcessor

                v_path = hf_hub_download(MODEL2_REPO_ID, "onnx/vision_model_int8.onnx")
                t_path = hf_hub_download(MODEL2_REPO_ID, "onnx/text_model_int8.onnx")
                self._image_processor = SiglipImageProcessor.from_pretrained(MODEL2_REPO_ID)
                self._tokenizer = AutoTokenizer.from_pretrained(MODEL2_REPO_ID)

                opts = ort.SessionOptions()
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                opts.intra_op_num_threads = min(8, os.cpu_count() or 4)
                self._vision_sess = ort.InferenceSession(
                    v_path, sess_options=opts, providers=["CPUExecutionProvider"]
                )
                self._text_sess = ort.InferenceSession(
                    t_path, sess_options=opts, providers=["CPUExecutionProvider"]
                )
                self._load_error = None
                return True
            except Exception as exc:
                self._load_error = f"Model 2 load failed ({type(exc).__name__}): {exc}"
                logger.warning(self._load_error)
                return False

    def _ensure_projection_head(self) -> bool:
        if self._proj_head is not None:
            return True
        if not PROJECTION_HEAD_CKPT.exists():
            return False
        with self._lock:
            if self._proj_head is not None:
                return True
            try:
                import torch
                from backend.ml.training.train_model2_projection_head import CompatibilityProjectionHead

                ckpt = torch.load(PROJECTION_HEAD_CKPT, map_location="cpu", weights_only=False)
                cats = list(ckpt["coarse_categories"])
                head = CompatibilityProjectionHead(
                    embed_dim=int(ckpt["embed_dim"]),
                    num_categories=len(cats),
                )
                head.load_state_dict(ckpt["state_dict"])
                head.eval()
                self._proj_head = head
                self._proj_cat_map = {c: i for i, c in enumerate(cats)}
                return True
            except Exception as exc:
                logger.warning("Optional Model 2 projection head unavailable: %s", exc)
                return False

    def embed_image(
        self,
        image: Image.Image,
        *,
        content_key: Optional[str] = None,
        image_bytes: Optional[bytes] = None,
        force_enable: bool = False,
    ) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
        flags = get_ml_feature_flags()
        if not force_enable and not flags.model2_visual_matcher_enabled:
            return None, {"used_model": False, "fallback_reason": "disabled_by_feature_flag"}

        key = content_key or (hash_bytes(image_bytes) if image_bytes else None)
        if key:
            cached = self._cache.get(MODEL2_VERSION, f"img:{key}")
            if cached is not None:
                return cached, {"used_model": True, "cache_hit": True, "model_version": MODEL2_VERSION}

        if not self._ensure_loaded(flags.min_available_ram_gb):
            return None, {"used_model": False, "fallback_reason": self._load_error or "model_unavailable"}

        try:
            t0 = time.perf_counter()
            proc = self._image_processor(images=[image.convert("RGB")], return_tensors="np")
            pv = proc["pixel_values"].astype(np.float32)
            v_in = self._vision_sess.get_inputs()[0].name
            v_outs = [o.name for o in self._vision_sess.get_outputs()]
            out_idx = next((i for i, n in enumerate(v_outs) if "embed" in n or "pooler" in n), 0)
            arr = np.asarray(self._vision_sess.run(None, {v_in: pv})[out_idx], dtype=np.float32)
            vec = _l2_norm(arr[0] if arr.ndim == 2 else arr.mean(axis=1)[0])
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            if key:
                self._cache.put(MODEL2_VERSION, f"img:{key}", vec)
            return vec, {
                "used_model": True,
                "cache_hit": False,
                "latency_ms": latency_ms,
                "model_version": MODEL2_VERSION,
            }
        except Exception as exc:
            logger.warning("Model 2 image embedding failed: %s", exc)
            return None, {"used_model": False, "fallback_reason": f"inference_error:{type(exc).__name__}"}

    def score_visual_pair(
        self,
        vec_a: np.ndarray,
        vec_b: np.ndarray,
        *,
        cat_a: str = "tops",
        cat_b: str = "footwear",
        cultural_context: str = "universal",
        force_projection_head: bool = False,
    ) -> Dict[str, Any]:
        """
        Compute bounded 0..100 visual compatibility signal from two L2-normalized embeddings.
        The optional Low-Rank Residual Projection Head is ONLY used when:
          1. Explicitly enabled (`ML_MODEL2_PROJECTION_HEAD_ENABLED=true` or `force_projection_head`), AND
          2. `cultural_context` is `"western"` or `"universal"` (NEVER forced onto Indian ethnic outfits!).
        """
        cos = float(np.clip(np.dot(_l2_norm(vec_a), _l2_norm(vec_b)), -1.0, 1.0))
        # Map typical fashion cosine range [0.05, 0.85] smoothly to [25, 95]
        cosine_score_100 = float(np.clip(25.0 + ((cos - 0.05) / 0.80) * 70.0, 20.0, 96.0))

        flags = get_ml_feature_flags()
        allow_head = (
            (force_projection_head or flags.model2_projection_head_enabled)
            and cultural_context.strip().lower() in ("western", "universal")
            and self._ensure_projection_head()
        )

        if allow_head and self._proj_head is not None:
            import torch

            ia = self._proj_cat_map.get(cat_a.lower(), self._proj_cat_map.get("tops", 0))
            ib = self._proj_cat_map.get(cat_b.lower(), self._proj_cat_map.get("footwear", 0))
            with torch.no_grad():
                u = torch.from_numpy(_l2_norm(vec_a)).unsqueeze(0)
                v = torch.from_numpy(_l2_norm(vec_b)).unsqueeze(0)
                logit = self._proj_head(u, v, torch.tensor([ia]), torch.tensor([ib]))
                prob = float(torch.sigmoid(logit).item())
            proj_score_100 = float(np.clip(20.0 + prob * 76.0, 20.0, 96.0))
            return {
                "visual_score_100": round(proj_score_100, 2),
                "raw_cosine": round(cos, 4),
                "method": "marqo_siglip_int8_plus_western_compat_head",
                "projection_head_applied": True,
            }

        return {
            "visual_score_100": round(cosine_score_100, 2),
            "raw_cosine": round(cos, 4),
            "method": "marqo_siglip_int8_cosine",
            "projection_head_applied": False,
        }

    def get_cache_stats(self) -> Dict[str, Any]:
        return self._cache.get_stats()


_MATCHER_SINGLETON: Optional[OptionalVisualMatcher] = None


def get_optional_visual_matcher() -> OptionalVisualMatcher:
    global _MATCHER_SINGLETON
    if _MATCHER_SINGLETON is None:
        _MATCHER_SINGLETON = OptionalVisualMatcher()
    return _MATCHER_SINGLETON
