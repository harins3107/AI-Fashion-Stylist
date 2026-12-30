"""
AI Fashion Stylist — Person Scanning + Person Analysis

Modes:
  body             — analyze a full-body image file (Stage 2)
  face             — analyze a face image file (Stage 3)
  scan-face        — camera face capture → face analysis (Stage 4)
  scan-body        — camera body capture → body analysis (Stage 5)
  upload-face      — upload face photo → face analysis (Stage 6)
  upload-body      — upload body photo → body analysis (Stage 6)
  personal         — Personal Analysis: face + body combined profile (Stage 7)
  scan-personal    — camera face + body capture → Personal Analysis (Stage 7)
  upload-personal  — upload face + body photos → Personal Analysis (Stage 7)
  menu             — interactive PERSON ANALYSIS chooser

Architecture:
  Camera Capture ─────┐
                      ├──> analyze_face / analyze_body ──> analyze_person
  Photo Upload ───────┘
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

# FastAPI ASGI application entry point (`uvicorn backend.main:app --host 127.0.0.1 --port 5000`)
from backend.app import app, create_app  # noqa: E402, F401


def _first_image(folder: Path) -> Path:
    candidates = sorted(
        list(folder.glob("*.jpg"))
        + list(folder.glob("*.jpeg"))
        + list(folder.glob("*.png"))
        + list(folder.glob("*.webp"))
    )
    if not candidates:
        raise FileNotFoundError(
            f"No test images in {folder}. Add a JPG/PNG/WEBP file."
        )
    return candidates[0]


def _print_json(data: dict) -> None:
    print(json.dumps(data, indent=2))


def run_body(image_path: Path) -> dict:
    from analysis.body import analyze_body

    output_dir = BACKEND_ROOT / "output" / "body"
    print("Stage 2 — Body analysis")
    print(f"  Input : {image_path}")
    print(f"  Output: {output_dir}")
    print()
    result = analyze_body(image_path, output_dir=output_dir)
    _print_json(
        {
            "person_detected": result.get("person_detected"),
            "pose_confidence": result.get("pose_confidence"),
            "measurements": result.get("measurements"),
            "ratios": result.get("ratios"),
            "proportion_analysis": result.get("proportion_analysis"),
            "error": result.get("error"),
            "warning": result.get("warning"),
            "annotated_image_path": result.get("annotated_image_path"),
            "json_path": result.get("json_path"),
        }
    )
    return result


def run_face(image_path: Path) -> dict:
    from analysis.face import analyze_face

    output_dir = BACKEND_ROOT / "output" / "face"
    print("Stage 3 — Face analysis")
    print(f"  Input : {image_path}")
    print(f"  Output: {output_dir}")
    print()
    result = analyze_face(image_path, output_dir=output_dir)
    _print_json(
        {
            "face_detected": result.get("face_detected"),
            "face_shape": result.get("face_shape"),
            "measurements": result.get("measurements"),
            "error": result.get("error"),
            "warning": result.get("warning"),
            "annotated_image_path": result.get("annotated_image_path"),
            "json_path": result.get("json_path"),
            "disclaimer": result.get("disclaimer"),
        }
    )
    return result


def run_scan_face(camera_index: int = 0) -> dict | None:
    """Stage 4: camera capture → analyze_face()."""
    from analysis.face import analyze_face
    from capture.face_scan import scan_face_from_camera

    print("Stage 4 — Scan Face (camera)")
    print("  Tips: face the camera, keep straight, good lighting, no heavy filters.")
    print("  Controls: SPACE=capture when READY | C=force | ESC=cancel")
    print()

    scan = scan_face_from_camera(camera_index=camera_index)
    print(f"  Capture: {scan.message}")
    if scan.cancelled or not scan.captured or scan.image_bgr is None:
        print("  No image to analyze.")
        return None

    capture_dir = BACKEND_ROOT / "output" / "face"
    capture_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = f"camera_face_{stamp}"
    raw_path = capture_dir / f"{stem}_capture.jpg"

    import cv2

    cv2.imwrite(str(raw_path), scan.image_bgr)
    print(f"  Saved capture: {raw_path}")
    print("  Running face analysis pipeline...")
    print()

    result = analyze_face(
        scan.image_bgr,
        output_dir=capture_dir,
        save_name=stem,
    )
    result["source"] = "camera"
    result["capture_path"] = str(raw_path)
    result["capture_message"] = scan.message

    _print_json(
        {
            "source": "camera",
            "face_detected": result.get("face_detected"),
            "face_shape": result.get("face_shape"),
            "measurements": result.get("measurements"),
            "error": result.get("error"),
            "warning": result.get("warning"),
            "capture_path": result.get("capture_path"),
            "annotated_image_path": result.get("annotated_image_path"),
            "json_path": result.get("json_path"),
            "disclaimer": result.get("disclaimer"),
        }
    )
    return result


def run_scan_body(camera_index: int = 0) -> dict | None:
    """Stage 5: camera capture → analyze_body()."""
    from analysis.body import analyze_body
    from capture.body_scan import scan_body_from_camera

    print("Stage 5 — Scan Body (camera)")
    print("  Tips: stand straight, full body in frame, arms slightly out, good lighting.")
    print("  Controls: SPACE=capture when READY | C=force | ESC=cancel")
    print()

    scan = scan_body_from_camera(camera_index=camera_index)
    print(f"  Capture: {scan.message}")
    if scan.cancelled or not scan.captured or scan.image_bgr is None:
        print("  No image to analyze.")
        return None

    capture_dir = BACKEND_ROOT / "output" / "body"
    capture_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = f"camera_body_{stamp}"
    raw_path = capture_dir / f"{stem}_capture.jpg"

    import cv2

    cv2.imwrite(str(raw_path), scan.image_bgr)
    print(f"  Saved capture: {raw_path}")
    print("  Running body analysis pipeline...")
    print()

    result = analyze_body(
        scan.image_bgr,
        output_dir=capture_dir,
        save_name=stem,
    )
    result["source"] = "camera"
    result["capture_path"] = str(raw_path)
    result["capture_message"] = scan.message

    _print_json(
        {
            "source": "camera",
            "person_detected": result.get("person_detected"),
            "pose_confidence": result.get("pose_confidence"),
            "measurements": result.get("measurements"),
            "ratios": result.get("ratios"),
            "proportion_analysis": result.get("proportion_analysis"),
            "error": result.get("error"),
            "warning": result.get("warning"),
            "capture_path": result.get("capture_path"),
            "annotated_image_path": result.get("annotated_image_path"),
            "json_path": result.get("json_path"),
        }
    )
    return result


def run_upload_face(image_path: Path | None = None) -> dict | None:
    """
    Stage 6: upload face photo → SAME analyze_face() as camera.
    """
    from analysis.face import analyze_face
    from capture.upload import upload_photo

    print("Stage 6 — Upload Face Photo")
    print("  Accepted: JPG, JPEG, PNG, WEBP")
    print()

    initial = BACKEND_ROOT / "test_images" / "face"
    uploaded = upload_photo(
        kind="face",
        path=image_path,
        use_dialog=image_path is None,
        initial_dir=initial if initial.exists() else None,
    )
    print(f"  {uploaded.message}")
    if not uploaded.ok or uploaded.image_bgr is None:
        return None

    output_dir = BACKEND_ROOT / "output" / "face"
    stem = f"upload_face_{uploaded.path.stem}" if uploaded.path else "upload_face"
    print("  Running face analysis pipeline (same as camera capture)...")
    print()

    result = analyze_face(
        uploaded.image_bgr,
        output_dir=output_dir,
        save_name=stem,
    )
    result["source"] = "upload"
    result["upload_path"] = str(uploaded.path) if uploaded.path else None

    _print_json(
        {
            "source": "upload",
            "upload_path": result.get("upload_path"),
            "face_detected": result.get("face_detected"),
            "face_shape": result.get("face_shape"),
            "measurements": result.get("measurements"),
            "error": result.get("error"),
            "warning": result.get("warning"),
            "annotated_image_path": result.get("annotated_image_path"),
            "json_path": result.get("json_path"),
            "disclaimer": result.get("disclaimer"),
        }
    )
    return result


def run_upload_body(image_path: Path | None = None) -> dict | None:
    """
    Stage 6: upload full-body photo → SAME analyze_body() as camera.
    """
    from analysis.body import analyze_body
    from capture.upload import upload_photo

    print("Stage 6 — Upload Full Body Photo")
    print("  Accepted: JPG, JPEG, PNG, WEBP")
    print()

    initial = BACKEND_ROOT / "test_images" / "body"
    uploaded = upload_photo(
        kind="body",
        path=image_path,
        use_dialog=image_path is None,
        initial_dir=initial if initial.exists() else None,
    )
    print(f"  {uploaded.message}")
    if not uploaded.ok or uploaded.image_bgr is None:
        return None

    output_dir = BACKEND_ROOT / "output" / "body"
    stem = f"upload_body_{uploaded.path.stem}" if uploaded.path else "upload_body"
    print("  Running body analysis pipeline (same as camera capture)...")
    print()

    result = analyze_body(
        uploaded.image_bgr,
        output_dir=output_dir,
        save_name=stem,
    )
    result["source"] = "upload"
    result["upload_path"] = str(uploaded.path) if uploaded.path else None

    _print_json(
        {
            "source": "upload",
            "upload_path": result.get("upload_path"),
            "person_detected": result.get("person_detected"),
            "pose_confidence": result.get("pose_confidence"),
            "measurements": result.get("measurements"),
            "ratios": result.get("ratios"),
            "proportion_analysis": result.get("proportion_analysis"),
            "error": result.get("error"),
            "warning": result.get("warning"),
            "annotated_image_path": result.get("annotated_image_path"),
            "json_path": result.get("json_path"),
        }
    )
    return result


def run_personal(
    face_image: Path | None = None,
    body_image: Path | None = None,
) -> dict:
    """Stage 7: Personal Analysis (Face + Body)."""
    from analysis.profile import analyze_person, print_person_profile

    output_dir = BACKEND_ROOT / "output" / "personal"
    print("Stage 7 — Personal Analysis (Face + Body)")

    face_path = face_image or _first_image(BACKEND_ROOT / "test_images" / "face")
    body_path = body_image or _first_image(BACKEND_ROOT / "test_images" / "body")
    if not face_path.exists():
        raise FileNotFoundError(f"Face image not found: {face_path}")
    if not body_path.exists():
        raise FileNotFoundError(f"Body image not found: {body_path}")

    print(f"  Face input : {face_path}")
    print(f"  Body input : {body_path}")
    print(f"  Output dir : {output_dir}")
    print()

    result = analyze_person(
        face_image=face_path,
        body_image=body_path,
        output_dir=output_dir,
        save_name="person_profile",
    )
    print_person_profile(result)
    print()
    print("JSON Profile Output:")
    _print_json(result)
    return result


def run_scan_personal(camera_index: int = 0) -> dict | None:
    """Stage 7: Camera capture face + body → Personal Analysis."""
    from analysis.profile import analyze_person, print_person_profile
    from capture.body_scan import scan_body_from_camera
    from capture.face_scan import scan_face_from_camera

    print("Stage 7 — Personal Analysis: Camera Scan (Face + Body)")
    print("=" * 60)
    print("Step 1 of 2: Face Scan")
    print("  Tips: face the camera, keep straight, good lighting.")
    print("  Controls: SPACE=capture when READY | C=force | ESC=cancel")
    print()

    face_scan = scan_face_from_camera(camera_index=camera_index)
    print(f"  Face Capture: {face_scan.message}")
    if face_scan.cancelled or not face_scan.captured or face_scan.image_bgr is None:
        print("  Face scan cancelled or failed. Personal Analysis aborted.")
        return None

    print()
    print("Step 2 of 2: Full Body Scan")
    print("  Tips: step back, stand straight, arms slightly away.")
    print("  Controls: SPACE=capture when READY | C=force | ESC=cancel")
    print()

    body_scan = scan_body_from_camera(camera_index=camera_index)
    print(f"  Body Capture: {body_scan.message}")
    if body_scan.cancelled or not body_scan.captured or body_scan.image_bgr is None:
        print("  Body scan cancelled or failed. Personal Analysis aborted.")
        return None

    output_dir = BACKEND_ROOT / "output" / "personal"
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = f"personal_scan_{stamp}"

    import cv2
    raw_face_path = output_dir / f"{stem}_face_capture.jpg"
    raw_body_path = output_dir / f"{stem}_body_capture.jpg"
    cv2.imwrite(str(raw_face_path), face_scan.image_bgr)
    cv2.imwrite(str(raw_body_path), body_scan.image_bgr)

    print()
    print("Running Personal Analysis pipeline (Face + Body)...")
    print()

    result = analyze_person(
        face_image=face_scan.image_bgr,
        body_image=body_scan.image_bgr,
        output_dir=output_dir,
        save_name=stem,
    )
    result["sources"] = {"face": "camera", "body": "camera"}
    if result.get("face_analysis"):
        result["face_analysis"]["source"] = "camera"
        result["face_analysis"]["capture_path"] = str(raw_face_path)
    if result.get("body_analysis"):
        result["body_analysis"]["source"] = "camera"
        result["body_analysis"]["capture_path"] = str(raw_body_path)

    print_person_profile(result)
    print()
    print("JSON Profile Output:")
    _print_json(result)
    return result


def run_upload_personal(
    face_path: Path | None = None,
    body_path: Path | None = None,
) -> dict | None:
    """Stage 7: Upload face + body photos → Personal Analysis."""
    from analysis.profile import analyze_person, print_person_profile
    from capture.upload import upload_photo

    print("Stage 7 — Personal Analysis: Upload Photos (Face + Body)")
    print("=" * 60)
    print("Step 1 of 2: Upload Face Photo")
    print("  Accepted: JPG, JPEG, PNG, WEBP")
    print()

    initial_face = BACKEND_ROOT / "test_images" / "face"
    up_face = upload_photo(
        kind="face",
        path=face_path,
        use_dialog=face_path is None,
        initial_dir=initial_face if initial_face.exists() else None,
    )
    print(f"  {up_face.message}")
    if not up_face.ok or up_face.image_bgr is None:
        print("  Face photo upload cancelled or failed. Personal Analysis aborted.")
        return None

    print()
    print("Step 2 of 2: Upload Full Body Photo")
    print("  Accepted: JPG, JPEG, PNG, WEBP")
    print()

    initial_body = BACKEND_ROOT / "test_images" / "body"
    up_body = upload_photo(
        kind="body",
        path=body_path,
        use_dialog=body_path is None,
        initial_dir=initial_body if initial_body.exists() else None,
    )
    print(f"  {up_body.message}")
    if not up_body.ok or up_body.image_bgr is None:
        print("  Body photo upload cancelled or failed. Personal Analysis aborted.")
        return None

    output_dir = BACKEND_ROOT / "output" / "personal"
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = f"personal_upload_{stamp}"

    print()
    print("Running Personal Analysis pipeline (Face + Body)...")
    print()

    result = analyze_person(
        face_image=up_face.image_bgr,
        body_image=up_body.image_bgr,
        output_dir=output_dir,
        save_name=stem,
    )
    result["sources"] = {"face": "upload", "body": "upload"}
    if result.get("face_analysis"):
        result["face_analysis"]["source"] = "upload"
        result["face_analysis"]["upload_path"] = str(up_face.path) if up_face.path else None
    if result.get("body_analysis"):
        result["body_analysis"]["source"] = "upload"
        result["body_analysis"]["upload_path"] = str(up_body.path) if up_body.path else None

    print_person_profile(result)
    print()
    print("JSON Profile Output:")
    _print_json(result)
    return result


def run_upload_menu() -> None:
    print()
    print("  Upload Photos")
    print("  [1]  Upload Face Photo")
    print("  [2]  Upload Full Body Photo")
    print("  [3]  Upload Face & Body (Personal Analysis)")
    print("  [0]  Back")
    print()
    choice = input("Select option: ").strip()
    if choice == "1":
        run_upload_face()
    elif choice == "2":
        run_upload_body()
    elif choice == "3":
        run_upload_personal()
    elif choice == "0":
        return
    else:
        print("Unknown option.")


def run_menu(camera_index: int = 0) -> None:
    print()
    print("=" * 40)
    print("  PERSON ANALYSIS")
    print("=" * 40)
    print()
    print("How would you like to scan yourself?")
    print()
    print("  [1]  Scan Face (Camera)")
    print("  [2]  Scan Body (Camera)")
    print("  [3]  Scan Face & Body (Personal Analysis via Camera)")
    print("  [4]  Upload Photos")
    print("  [5]  Personal Analysis (Sample Images)")
    print("  [6]  Launch Web Test UI")
    print("  [0]  Exit")
    print()
    choice = input("Select option: ").strip()

    if choice == "1":
        run_scan_face(camera_index=camera_index)
    elif choice == "2":
        run_scan_body(camera_index=camera_index)
    elif choice == "3":
        run_scan_personal(camera_index=camera_index)
    elif choice == "4":
        run_upload_menu()
    elif choice == "5":
        run_personal()
    elif choice == "6":
        from ui import run_ui
        run_ui()
    elif choice == "0":
        print("Bye.")
    else:
        print("Unknown option.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Person analysis CLI"
    )
    parser.add_argument(
        "--mode",
        choices=(
            "body",
            "face",
            "personal",
            "profile",
            "person",
            "scan-face",
            "scan-body",
            "scan-personal",
            "scan-person",
            "upload-face",
            "upload-body",
            "upload-personal",
            "upload-person",
            "api",
            "ui",
            "menu",
        ),
        default="menu",
        help="Which flow to run (default: menu)",
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help="Image path for file / upload modes",
    )
    parser.add_argument(
        "--face-image",
        type=Path,
        default=None,
        help="Face image path for personal analysis mode",
    )
    parser.add_argument(
        "--body-image",
        type=Path,
        default=None,
        help="Body image path for personal analysis mode",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Camera index for scan modes (default: 0)",
    )
    args = parser.parse_args()

    # If --image or specific images are given and mode was left as default "menu",
    # automatically route to the corresponding analysis mode
    mode = args.mode
    if mode == "menu":
        if args.face_image and args.body_image:
            mode = "personal"
        elif args.image is not None:
            img_str = str(args.image).lower()
            if "face" in img_str:
                mode = "face"
            else:
                mode = "body"

    if mode == "menu":
        run_menu(camera_index=args.camera)
    elif mode == "api":
        import uvicorn
        from backend.core.config import get_settings

        settings = get_settings()
        uvicorn.run(
            "backend.main:app",
            host=settings.backend_host,
            port=settings.backend_port,
            reload=False,
        )
    elif mode == "ui":
        from ui import run_ui
        run_ui()
    elif mode == "scan-face":
        run_scan_face(camera_index=args.camera)
    elif mode == "scan-body":
        run_scan_body(camera_index=args.camera)
    elif mode in ("scan-personal", "scan-person"):
        run_scan_personal(camera_index=args.camera)
    elif mode == "upload-face":
        run_upload_face(image_path=args.image or args.face_image)
    elif mode == "upload-body":
        run_upload_body(image_path=args.image or args.body_image)
    elif mode in ("upload-personal", "upload-person"):
        run_upload_personal(face_path=args.face_image, body_path=args.body_image)
    elif mode in ("personal", "profile", "person"):
        face_img = args.face_image
        body_img = args.body_image
        if face_img is None and args.image is not None and "face" in str(args.image).lower():
            face_img = args.image
        if body_img is None and args.image is not None and "body" in str(args.image).lower():
            body_img = args.image
        run_personal(face_image=face_img, body_image=body_img)
    elif mode == "body":
        image_path = args.image or args.body_image or _first_image(BACKEND_ROOT / "test_images" / "body")
        if not image_path.exists():
            raise SystemExit(f"Image not found: {image_path}")
        run_body(image_path)
    else:  # face
        image_path = args.image or args.face_image or _first_image(BACKEND_ROOT / "test_images" / "face")
        if not image_path.exists():
            raise SystemExit(f"Image not found: {image_path}")
        run_face(image_path)


if __name__ == "__main__":
    main()
