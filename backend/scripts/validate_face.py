import sys
import os
import numpy as np

# Add project root to sys.path
project_root = r"C:\\Users\\Lenovo\\Downloads\\AI-Fashion-Stylist"
sys.path.append(project_root)

from backend.analysis.face import analyze_face

# Directory containing face test images
img_dir = os.path.join(project_root, "backend", "test_images", "face")
if not os.path.isdir(img_dir):
    print(f"Test image directory not found: {img_dir}")
    sys.exit(1)

images = [f for f in os.listdir(img_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
if not images:
    print("No test images found in the folder.")
    sys.exit(0)

print("Running face-shape classifier on test images:\n")
for img_name in images:
    img_path = os.path.join(img_dir, img_name)
    result = analyze_face(img_path)
    face_res = result.get('face_shape', {})
    print(f"Image: {img_name}")
    print(f"  Predicted: {face_res.get('category', 'N/A')}")
    print(f"  Confidence: {face_res.get('confidence', 0.0):.3f} (ambiguous: {face_res.get('ambiguous')})")
    print("  Normalized scores:")
    for shape, score in face_res.get('scores', {}).items():
        print(f"    {shape:8}: {score:.3f}")
    print("  Ratios used:")
    for key, val in face_res.get('ratios_used', {}).items():
        print(f"    {key:24}: {val:.4f}")
    print()
