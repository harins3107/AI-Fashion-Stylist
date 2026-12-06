import os
import sys
from pathlib import Path
import cv2
import numpy as np
import math

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from analysis.garment_preprocessor import get_garment_preprocessor
from analysis.pose import PoseEstimator


def transfer_garment_realistic(
    person_bgr: np.ndarray,
    garment_bgr: np.ndarray,
    category: str = "dress",
    keypoints: dict | None = None,
) -> np.ndarray:
    p_h, p_w = person_bgr.shape[:2]
    result_bgr = person_bgr.copy()

    # 1. Preprocess garment
    preprocessor = get_garment_preprocessor()
    prep = preprocessor.prepare_garment(garment_bgr, declared_category=category, save_asset=False)
    if not prep.get("ok"):
        return result_bgr

    # Decode prepared RGBA
    _, b64 = prep["prepared_data_url"].split(",", 1)
    import base64
    raw = base64.b64decode(b64)
    g_rgba = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if g_rgba is None or g_rgba.shape[2] != 4:
        return result_bgr

    g_bgr = g_rgba[:, :, :3]
    g_alpha = g_rgba[:, :, 3]
    g_h, g_w = g_rgba.shape[:2]

    # Crop garment to non-zero alpha bounding box
    ys, xs = np.nonzero(g_alpha > 10)
    if len(xs) > 0:
        gx1, gx2 = xs.min(), xs.max()
        gy1, gy2 = ys.min(), ys.max()
        g_bgr = g_bgr[gy1:gy2, gx1:gx2]
        g_alpha = g_alpha[gy1:gy2, gx1:gx2]
        g_h, g_w = g_bgr.shape[:2]

    # 2. Extract pose landmarks
    ls = keypoints.get("left_shoulder")
    rs = keypoints.get("right_shoulder")
    lh = keypoints.get("left_hip")
    rh = keypoints.get("right_hip")
    le = keypoints.get("left_elbow")
    re = keypoints.get("right_elbow")
    lw = keypoints.get("left_wrist")
    rw = keypoints.get("right_wrist")
    lk = keypoints.get("left_knee")
    rk = keypoints.get("right_knee")

    cat_lower = category.lower()

    if ls and rs and (lh or rh):
        shoulder_w = math.hypot(rs[0] - ls[0], rs[1] - ls[1])
        mid_shoulder_x = (ls[0] + rs[0]) / 2.0
        min_shoulder_y = min(ls[1], rs[1])
        hip_w = math.hypot(rh[0] - lh[0], rh[1] - lh[1]) if (lh and rh) else shoulder_w * 0.85
        mid_hip_y = (lh[1] + rh[1]) / 2.0 if (lh and rh) else min_shoulder_y + shoulder_w * 1.5

        if cat_lower in ["dress", "dresses", "outerwear", "coat"]:
            top_y = int(min_shoulder_y - shoulder_w * 0.18)
            target_w = int(max(shoulder_w, hip_w) * 1.50)
            target_h = int(shoulder_w * 2.8)
            dest_x1 = max(0, int(mid_shoulder_x - target_w / 2.0))
            dest_x2 = min(p_w, int(mid_shoulder_x + target_w / 2.0))
            dest_y1 = max(0, top_y)
            dest_y2 = min(p_h, top_y + target_h)

        elif cat_lower in ["upper_body", "tops", "shirt", "blouse", "polo"]:
            top_y = int(min_shoulder_y - shoulder_w * 0.16)
            target_w = int(shoulder_w * 1.35)
            target_h = int(mid_hip_y - top_y + shoulder_w * 0.20)
            dest_x1 = max(0, int(mid_shoulder_x - target_w / 2.0))
            dest_x2 = min(p_w, int(mid_shoulder_x + target_w / 2.0))
            dest_y1 = max(0, top_y)
            dest_y2 = min(p_h, top_y + target_h)

        elif cat_lower in ["lower_body", "bottoms", "pants", "trousers", "skirt"]:
            top_y = int(mid_hip_y - shoulder_w * 0.15)
            target_w = int(hip_w * 1.45)
            knee_y = (lk[1] + rk[1]) / 2.0 if (lk and rk) else p_h * 0.75
            target_h = int(p_h * 0.88 - top_y)
            dest_x1 = max(0, int(mid_shoulder_x - target_w / 2.0))
            dest_x2 = min(p_w, int(mid_shoulder_x + target_w / 2.0))
            dest_y1 = max(0, top_y)
            dest_y2 = min(p_h, top_y + target_h)

        else:
            dest_x1, dest_x2 = int(p_w * 0.25), int(p_w * 0.75)
            dest_y1, dest_y2 = int(p_h * 0.20), int(p_h * 0.75)
    else:
        dest_x1, dest_x2 = int(p_w * 0.22), int(p_w * 0.78)
        dest_y1, dest_y2 = int(p_h * 0.18), int(p_h * 0.78)

    bw = max(10, dest_x2 - dest_x1)
    bh = max(10, dest_y2 - dest_y1)

    warped_garment = cv2.resize(g_bgr, (bw, bh), interpolation=cv2.INTER_LANCZOS4)
    warped_alpha = cv2.resize(g_alpha, (bw, bh), interpolation=cv2.INTER_LINEAR)
    warped_alpha = cv2.GaussianBlur(warped_alpha, (3, 3), 0.8)

    garment_canvas = np.zeros_like(person_bgr)
    garment_canvas[dest_y1:dest_y2, dest_x1:dest_x2] = warped_garment

    alpha_canvas = np.zeros((p_h, p_w), dtype=np.float32)
    alpha_canvas[dest_y1:dest_y2, dest_x1:dest_x2] = (warped_alpha.astype(float) / 255.0)

    # Arm occlusion recovery
    arm_mask = np.zeros((p_h, p_w), dtype=np.uint8)
    for wrist, elbow in [(lw, le), (rw, re)]:
        if wrist and elbow and wrist[1] > 0 and elbow[1] > 0:
            p1 = (int(elbow[0]), int(elbow[1]))
            p2 = (int(wrist[0]), int(wrist[1]))
            thickness = max(8, int(bw * 0.12))
            cv2.line(arm_mask, p1, p2, 255, thickness=thickness)
            cv2.circle(arm_mask, p2, int(thickness * 0.8), 255, -1)

    if arm_mask.sum() > 0:
        hsv_person = cv2.cvtColor(person_bgr, cv2.COLOR_BGR2HSV)
        lower_skin = np.array([0, 20, 50], dtype=np.uint8)
        upper_skin = np.array([25, 255, 255], dtype=np.uint8)
        skin_mask = cv2.inRange(hsv_person, lower_skin, upper_skin)
        real_arm_skin = cv2.bitwise_and(arm_mask, skin_mask)
        real_arm_skin = cv2.dilate(real_arm_skin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        arm_alpha = (real_arm_skin.astype(float) / 255.0)
        alpha_canvas = alpha_canvas * (1.0 - arm_alpha)

    alpha_3d = alpha_canvas[:, :, np.newaxis]
    result_bgr = (alpha_3d * garment_canvas.astype(float) + (1.0 - alpha_3d) * person_bgr.astype(float)).astype(np.uint8)

    return result_bgr


def run():
    model_path = BACKEND_DIR / "assets" / "tryon_models" / "model_fem_front.jpg"
    coat_path = BACKEND_DIR / "assets" / "tryon_garments" / "garment_brown_coat.jpg"
    polo_path = BACKEND_DIR / "assets" / "tryon_garments" / "garment_brown_polo.jpg"
    trousers_path = BACKEND_DIR / "assets" / "tryon_garments" / "garment_navy_trousers.jpg"

    person_bgr = cv2.imread(str(model_path))
    coat_bgr = cv2.imread(str(coat_path))
    polo_bgr = cv2.imread(str(polo_path))
    trousers_bgr = cv2.imread(str(trousers_path))

    estimator = PoseEstimator()
    pose_res = estimator.detect(person_bgr)
    kps = {}
    if pose_res.get("keypoints"):
        for k, v in pose_res["keypoints"].items():
            kps[k] = (v["x"], v["y"])

    print("1. Running Single Garment (Brown Coat Dress)...")
    single_out = transfer_garment_realistic(person_bgr, coat_bgr, category="dress", keypoints=kps)
    cv2.imwrite(str(BACKEND_DIR / "output" / "test_fitroom_coat.jpg"), single_out)
    print("   Saved -> backend/output/test_fitroom_coat.jpg")

    print("2. Running Top & Bottom (Brown Polo + Navy Trousers)...")
    # Fit trousers first
    with_trousers = transfer_garment_realistic(person_bgr, trousers_bgr, category="lower_body", keypoints=kps)
    # Fit polo on top
    complete_outfit = transfer_garment_realistic(with_trousers, polo_bgr, category="upper_body", keypoints=kps)
    cv2.imwrite(str(BACKEND_DIR / "output" / "test_fitroom_top_and_bottom.jpg"), complete_outfit)
    print("   Saved -> backend/output/test_fitroom_top_and_bottom.jpg")


if __name__ == "__main__":
    run()
