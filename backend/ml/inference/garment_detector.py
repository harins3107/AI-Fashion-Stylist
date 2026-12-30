"""
Optional Lazy-Loaded Model 1 Garment Detector (`yainage90/fashion-object-detection`).

Safeguards:
- Disabled by default (`ML_MODEL1_DETECTOR_ENABLED=false`).
- Lazy-loaded on first enabled request only (zero impact on FastAPI startup).
- Checks available RAM before loading; falls back cleanly to existing OpenCV pipeline
  if disabled, unavailable, low-confidence, or out of memory.
- Session-level LRU cache avoids re-detecting the same image bytes.
- Never replaces Gemini Vision / Ollama VLM as semantic attribute authorities
  (especially for Indian ethnic garments).
"""

from __future__ import annotations

import hashlib
import logging
import os
import threading
import time
from collections import OrderedDict
from typing import Any, Dict, List, Optional

from PIL import Image

from backend.ml.inference.ml_feature_flags import get_ml_feature_flags
from backend.ml.resource_guard import capture_resource_snapshot

logger = logging.getLogger("ai_fashion_stylist.ml.detector")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

MODEL1_REPO_ID = "yainage90/fashion-object-detection"


class OptionalGarmentDetector:
    """Lazy-loaded, session-cached Conditional-DETR-R50 fashion garment detector."""

    def __init__(self, max_cache_entries: int = 128) -> None:
        self._lock = threading.Lock()
        self._processor: Any = None
        self._model: Any = None
        self._load_error: Optional[str] = None
        self._cache: OrderedDict[str, Dict[str, Any]] = OrderedDict()
        self._max_cache = max_cache_entries

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._processor is not None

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
                    "falling back to OpenCV."
                )
                logger.warning(self._load_error)
                return False
            try:
                from transformers import AutoImageProcessor, AutoModelForObjectDetection

                self._processor = AutoImageProcessor.from_pretrained(MODEL1_REPO_ID)
                self._model = AutoModelForObjectDetection.from_pretrained(MODEL1_REPO_ID).eval().to("cpu")
                self._load_error = None
                return True
            except Exception as exc:
                self._load_error = f"Model 1 load failed ({type(exc).__name__}): {exc}"
                logger.warning(self._load_error)
                return False

    def detect(
        self,
        image: Image.Image,
        *,
        image_bytes: Optional[bytes] = None,
        force_enable: bool = False,
        score_threshold: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Detect garments in an image if Model 1 is enabled (or `force_enable=True` in offline tests).
        Always returns a safe dict with `used_model`, `fallback_reason`, `detections`, and `primary_box`.
        """
        flags = get_ml_feature_flags()
        if not force_enable and not flags.model1_detector_enabled:
            return {
                "ok": False,
                "used_model": False,
                "model_id": MODEL1_REPO_ID,
                "fallback_reason": "disabled_by_feature_flag",
                "detections": [],
                "primary_box": None,
            }

        thr = score_threshold if score_threshold is not None else flags.model1_score_threshold
        cache_key = None
        if image_bytes:
            cache_key = f"{hashlib.sha256(image_bytes).hexdigest()}:{thr:.2f}"
            with self._lock:
                if cache_key in self._cache:
                    self._cache.move_to_end(cache_key)
                    cached = dict(self._cache[cache_key])
                    cached["cache_hit"] = True
                    return cached

        if not self._ensure_loaded(flags.min_available_ram_gb):
            return {
                "ok": False,
                "used_model": False,
                "model_id": MODEL1_REPO_ID,
                "fallback_reason": self._load_error or "model_unavailable",
                "detections": [],
                "primary_box": None,
            }

        try:
            import torch

            rgb = image.convert("RGB")
            t0 = time.perf_counter()
            with torch.no_grad():
                inputs = self._processor(images=rgb, return_tensors="pt")
                outputs = self._model(**inputs)
                processed = self._processor.post_process_object_detection(
                    outputs,
                    threshold=thr,
                    target_sizes=torch.tensor([[rgb.height, rgb.width]]),
                )[0]
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

            detections: List[Dict[str, Any]] = []
            for sc, lbl, box in zip(
                processed["scores"].tolist(),
                processed["labels"].tolist(),
                processed["boxes"].tolist(),
            ):
                x1, y1, x2, y2 = [round(float(v), 1) for v in box]
                area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
                detections.append(
                    {
                        "label": str(self._model.config.id2label[int(lbl)]),
                        "score": round(float(sc), 4),
                        "box_xyxy": [x1, y1, x2, y2],
                        "area_ratio": round(area / float(max(1, rgb.width * rgb.height)), 4),
                    }
                )

            detections.sort(key=lambda d: (d["score"], d["area_ratio"]), reverse=True)
            if not detections:
                return {
                    "ok": False,
                    "used_model": True,
                    "model_id": MODEL1_REPO_ID,
                    "fallback_reason": "no_confident_detections",
                    "detections": [],
                    "primary_box": None,
                    "latency_ms": latency_ms,
                }

            result = {
                "ok": True,
                "used_model": True,
                "cache_hit": False,
                "model_id": MODEL1_REPO_ID,
                "score_threshold": thr,
                "latency_ms": latency_ms,
                "multiple_garments_detected": len(detections) >= 2,
                "detections": detections,
                "primary_box": detections[0]["box_xyxy"],
                "primary_label": detections[0]["label"],
            }
            if cache_key:
                with self._lock:
                    self._cache[cache_key] = dict(result)
                    self._cache.move_to_end(cache_key)
                    while len(self._cache) > self._max_cache:
                        self._cache.popitem(last=False)
            return result
        except Exception as exc:
            logger.warning("Model 1 inference failed; falling back to OpenCV: %s", exc)
            return {
                "ok": False,
                "used_model": False,
                "model_id": MODEL1_REPO_ID,
                "fallback_reason": f"inference_error:{type(exc).__name__}",
                "detections": [],
                "primary_box": None,
            }


_DETECTOR_SINGLETON: Optional[OptionalGarmentDetector] = None


def get_optional_garment_detector() -> OptionalGarmentDetector:
    global _DETECTOR_SINGLETON
    if _DETECTOR_SINGLETON is None:
        _DETECTOR_SINGLETON = OptionalGarmentDetector()
    return _DETECTOR_SINGLETON
