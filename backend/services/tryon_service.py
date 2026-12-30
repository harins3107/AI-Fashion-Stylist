"""
Virtual Try-On Service Facade.

Preserves the existing Virtual Try-On image-processing and garment preprocessing
pipelines (`backend.analysis.virtual_tryon` & `backend.analysis.garment_preprocessor`)
without replacing any image-processing pipeline with a text model.
"""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any

import cv2

from backend.core.config import get_settings
from backend.core.image_utils import data_url_to_bgr, file_to_data_url


def _looks_file() -> Path:
    return get_settings().backend_root / "output" / "try_on" / "saved_looks.json"


def load_saved_looks() -> list[dict[str, Any]]:
    looks_file = _looks_file()
    if not looks_file.exists():
        return []
    try:
        with open(looks_file, "r", encoding="utf-8") as fh:
            data = json.load(fh)
            return data if isinstance(data, list) else []
    except Exception:
        return []


def save_saved_looks(looks: list[dict[str, Any]]) -> None:
    looks_file = _looks_file()
    looks_file.parent.mkdir(parents=True, exist_ok=True)
    with open(looks_file, "w", encoding="utf-8") as fh:
        json.dump(looks, fh, indent=2)


def get_tryon_presets_payload() -> dict[str, Any]:
    """Return built-in studio model & garment presets matching existing contract."""
    backend_root = get_settings().backend_root
    model_dir = backend_root / "assets" / "tryon_models"
    garment_dir = backend_root / "assets" / "tryon_garments"

    models_meta = [
        {
            "id": "model_fem_front",
            "name": "Elena — Classic Athletic",
            "description": "Front-facing female full-body model in fitted neutral studio basics",
            "filename": "model_fem_front.jpg",
            "tag": "Female • Front Pose",
        },
        {
            "id": "model_fem_curvy",
            "name": "Maya — Curvy Fit",
            "description": "Curvy athletic female model with natural standing hand-on-hip pose",
            "filename": "model_fem_curvy.jpg",
            "tag": "Female • Curvy Silhouette",
        },
        {
            "id": "model_male_front",
            "name": "Marcus — Athletic Male",
            "description": "Male full-body model in neutral studio athletic shorts and tee",
            "filename": "model_male_front.jpg",
            "tag": "Male • Front Pose",
        },
        {
            "id": "model_fem_deeptone",
            "name": "Amara — Deep Skin Tone",
            "description": "Female full-body model with rich dark skin tone and high contrast",
            "filename": "model_fem_deeptone.jpg",
            "tag": "Female • Deep Tone",
        },
        {
            "id": "model_fem_pose2",
            "name": "Sora — Relaxed 3/4 Pose",
            "description": "Alternative standing model pose with subtle 3/4 posture",
            "filename": "model_fem_pose2.jpg",
            "tag": "Female • 3/4 Dynamic",
        },
    ]

    models = []
    for m in models_meta:
        p = model_dir / m["filename"]
        if p.exists():
            models.append(
                {
                    "id": m["id"],
                    "name": m["name"],
                    "description": m["description"],
                    "tag": m["tag"],
                    "path": f"assets/tryon_models/{m['filename']}",
                    "data_url": file_to_data_url(p),
                    "thumbnail_url": f"/models/{m['filename']}",
                }
            )

    garments_meta = [
        {
            "id": "garment_brown_coat",
            "name": "Belted Wrap Trench Coat Dress",
            "category": "Dresses",
            "tryon_category": "dress",
            "color": "Camel Brown",
            "colorHex": "#8B5A2B",
            "filename": "garment_brown_coat.jpg",
        },
        {
            "id": "garment_brown_polo",
            "name": "Ribbed Knit Polo Shirt",
            "category": "Tops",
            "tryon_category": "upper_body",
            "color": "Espresso Brown",
            "colorHex": "#4A2E1B",
            "filename": "garment_brown_polo.jpg",
        },
        {
            "id": "garment_navy_trousers",
            "name": "Pleated Tailored Trousers",
            "category": "Bottoms",
            "tryon_category": "lower_body",
            "color": "Navy Blue",
            "colorHex": "#1E293B",
            "filename": "garment_navy_trousers.jpg",
        },
    ]

    garments = []
    for g in garments_meta:
        p = garment_dir / g["filename"]
        if p.exists():
            garments.append(
                {
                    "id": g["id"],
                    "name": g["name"],
                    "category": g["category"],
                    "tryon_category": g["tryon_category"],
                    "color": g["color"],
                    "colorHex": g["colorHex"],
                    "data_url": file_to_data_url(p),
                    "thumbnail_url": f"/garments/{g['filename']}",
                }
            )

    return {"ok": True, "models": models, "garments": garments}


def prepare_garment_payload(
    *,
    garment_image: str | None,
    category: str = "upper_body",
    name: str = "Uploaded Garment",
) -> tuple[int, dict[str, Any]]:
    if not garment_image:
        return 400, {
            "ok": False,
            "error_code": "MISSING_IMAGE",
            "error": "Garment image is required.",
        }

    bgr = data_url_to_bgr(garment_image)
    if bgr is None:
        p = Path(garment_image)
        if p.exists() and p.is_file():
            bgr = cv2.imread(str(p))

    if bgr is None:
        return 400, {
            "ok": False,
            "error_code": "DECODE_ERROR",
            "error": "Could not decode garment image.",
        }

    from backend.analysis.garment_preprocessor import get_garment_preprocessor

    preprocessor = get_garment_preprocessor()
    prep_result = preprocessor.prepare_garment(
        bgr,
        declared_category=category,
        garment_name=name,
        save_asset=True,
    )
    return 200, prep_result


def execute_tryon_payload(
    *,
    person_image: str | None,
    garment_image: str | None,
    bottom_image: str | None = None,
    category: str = "upper_body",
    user_id: str | None = None,
    wardrobe_item_id: str | None = None,
) -> tuple[int, dict[str, Any]]:
    if not person_image:
        return 400, {
            "ok": False,
            "error_code": "MISSING_PERSON",
            "error": "Please provide a reference person photo.",
        }
    if not garment_image:
        return 400, {
            "ok": False,
            "error_code": "MISSING_GARMENT",
            "error": "Please select a clothing item to try on.",
        }

    from backend.analysis.virtual_tryon import get_tryon_engine

    engine = get_tryon_engine()
    res = engine.run_tryon(
        person_image=person_image,
        garment_image=garment_image,
        bottom_image=bottom_image,
        category=category,
        user_id=user_id,
        save_result=True,
    )
    if not res.get("ok"):
        return 400, res

    if wardrobe_item_id:
        res["wardrobe_item_id"] = wardrobe_item_id
    return 200, res


def list_user_saved_looks(user_id: str) -> dict[str, Any]:
    all_looks = load_saved_looks()
    user_looks = [lk for lk in all_looks if lk.get("user_id") == user_id]
    return {"ok": True, "looks": user_looks}


def save_user_look(
    *,
    user_id: str,
    look_id: str | None,
    name: str,
    items: list[dict[str, Any]],
    result_data_url: str | None,
    person_data_url: str | None,
) -> dict[str, Any]:
    final_id = look_id or f"look-{uuid.uuid4().hex[:10]}"
    new_look = {
        "id": final_id,
        "user_id": user_id,
        "name": name,
        "items": items,
        "result_data_url": result_data_url,
        "person_data_url": person_data_url,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    all_looks = load_saved_looks()
    all_looks = [lk for lk in all_looks if lk.get("id") != final_id]
    all_looks.insert(0, new_look)
    save_saved_looks(all_looks)
    return {"ok": True, "look": new_look}


def delete_user_look(*, user_id: str, look_id: str | None) -> tuple[int, dict[str, Any]]:
    if not look_id:
        return 400, {"ok": False, "error": "look_id is required"}

    all_looks = load_saved_looks()
    remaining = [
        lk
        for lk in all_looks
        if not (
            lk.get("id") == look_id
            and (lk.get("user_id") == user_id or user_id == "guest")
        )
    ]
    save_saved_looks(remaining)
    return 200, {"ok": True, "deleted_id": look_id}
