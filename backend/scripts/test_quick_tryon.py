import os
import sys
from pathlib import Path
import cv2

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from analysis.virtual_tryon import VirtualTryOnEngine, get_tryon_engine

def test():
    engine = get_tryon_engine()
    person_path = BACKEND_DIR / "test_images" / "body" / "standing_sample.jpg"
    garment_path = BACKEND_DIR / "test_images" / "bodycon1.png"

    print("Running try-on with person:", person_path, "garment:", garment_path)
    res = engine.run_tryon(
        person_image=person_path,
        garment_image=garment_path,
        category="dress"
    )

    print("Status:", res.get("status"), "OK:", res.get("ok"))
    print("Runtime ms:", res.get("runtime_ms"))
    print("Diagnostics:", res.get("diagnostics"))
    print("Saved file:", res.get("file_path"))
    assert res.get("ok") is True

if __name__ == "__main__":
    test()
