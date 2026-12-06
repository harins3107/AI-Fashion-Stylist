# AI Fashion Stylist — Person Scanning + Person Analysis

This module estimates **relative** face and body proportions from photos or camera captures.
It does **not** give real-world centimetre measurements, medical assessments, or fashion recommendations (those come later).

## Status

| Stage | Feature | Status |
|-------|---------|--------|
| 1 | Project inspection | Done |
| 2 | Body analysis (YOLO Pose) | Done |
| 3 | Face analysis (MediaPipe) | Done |
| 4 | Camera face scanning | Done |
| 5 | Camera body scanning | Done |
| 6 | Photo upload | Done |
| 7 | Combined person profile (Personal Analysis) | Done |

## Setup

```powershell
cd AI-Fashion-Stylist
# --system-site-packages: on some Windows PCs, App Control blocks torch DLLs
# inside a fresh venv; this reuses a working system PyTorch install.
python -m venv --system-site-packages .venv
.\.venv\Scripts\activate
pip install -r backend\requirements.txt
```

If the venv still cannot import `torch` (`WinError 4551`), run with system Python 3.11 instead (packages already installed globally on this machine):

```powershell
python backend\main.py --image backend\test_images\body\standing_sample.jpg
```

Run analysis:

```powershell
# Stage 2 — body
.\.venv\Scripts\python.exe backend\main.py --mode body --image path\to\full_body.jpg

# Stage 3 — face (file)
.\.venv\Scripts\python.exe backend\main.py --mode face --image path\to\face.jpg

# Stage 4 — camera face scan (then same face analysis pipeline)
.\.venv\Scripts\python.exe backend\main.py --mode scan-face

# Stage 5 — camera body scan (then same body analysis pipeline)
.\.venv\Scripts\python.exe backend\main.py --mode scan-body

# Stage 6 — upload photos (same analysis pipelines as camera)
.\.venv\Scripts\python.exe backend\main.py --mode upload-face --image path\to\face.jpg
.\.venv\Scripts\python.exe backend\main.py --mode upload-body --image path\to\full_body.jpg

# Stage 7 — Personal Analysis (face + body combined profile, keeping both sections separate)
.\.venv\Scripts\python.exe backend\main.py --mode personal
.\.venv\Scripts\python.exe backend\main.py --mode personal --face-image path\to\face.jpg --body-image path\to\full_body.jpg
.\.venv\Scripts\python.exe backend\main.py --mode scan-personal
.\.venv\Scripts\python.exe backend\main.py --mode upload-personal

# Interactive menu
.\.venv\Scripts\python.exe backend\main.py --mode menu

# Minimal Testing UI (web browser)
.\.venv\Scripts\python.exe backend\main.py --mode ui
# or directly:
.\.venv\Scripts\python.exe backend\ui.py
```

### Scan Face controls

| Key | Action |
|-----|--------|
| `SPACE` | Capture when status is **READY** |
| `C` | Force capture even if not fully ready |
| `ESC` / `Q` | Cancel |

Live preview checks: face present, size, centering in the oval, blur, multiple faces.
Capture code lives in `backend/capture/face_scan.py` and only returns an image; analysis always goes through `analyze_face()`.

### Scan Body controls

Same keys as face scan. Live preview uses YOLO Pose and checks:

- shoulders / hips / ankles visible
- full body height in frame
- upright stance
- body not cropped at edges
- arms slightly away (soft tip)
- blur / multiple people

Capture: `backend/capture/body_scan.py` → analysis: `analyze_body()`.

### Upload Photos (Stage 6)

Menu option **[3] Upload Photos**:

```text
[ Upload Face Photo ]
[ Upload Full Body Photo ]
```

Accepted formats: **JPG, JPEG, PNG, WEBP**.

Uploads use a file dialog (or `--image` path) via `backend/capture/upload.py`, then call the **same** `analyze_face()` / `analyze_body()` functions as camera captures — no separate AI logic.

Outputs:
- Body → `backend/output/body/`
- Face → `backend/output/face/`
- Personal Profile → `backend/output/personal/`

Models (downloaded on first setup):
- `backend/models/yolo11n-pose.pt`
- `backend/models/face_landmarker.task`
## Architecture

```text
Camera Capture ─────┐
                    ├──> analyze_face(image) / analyze_body(image) ──> analyze_person / build_person_profile
Photo Upload ───────┘
```

Capture code only produces images. Analysis is shared. Personal Analysis combines both into two separate sections within one profile.

```text
backend/
├── analysis/
│   ├── pose.py          # YOLO Pose → keypoints
│   ├── proportions.py   # normalized lengths, ratios, classification
│   ├── body.py          # body pipeline + annotated output
│   ├── face.py          # MediaPipe landmarks → face shape
│   └── profile.py       # Personal Analysis: Face + Body profile & screen formatter
├── capture/
│   ├── face_scan.py     # camera face guide + capture only (Stage 4)
│   ├── body_scan.py     # camera body guide + capture only (Stage 5)
│   └── upload.py        # photo pick/validate only (Stage 6)
├── models/              # pretrained weights
├── test_images/
├── output/
│   ├── body/
│   ├── face/
│   └── personal/
└── main.py
```

## Face shape estimation (transparent rules)

Lengths are normalized by **face height** (`face_height = 1.0`).

Primary ratios:

| Symbol | Meaning |
|--------|---------|
| `r` | `face_width / face_height` |
| `fj` | `forehead_width / jaw_width` |
| `cj` | `cheekbone_width / jaw_width` |
| `fc` | `forehead_width / cheekbone_width` |

Categories scored geometrically (highest score wins): `oval`, `round`, `square`, `heart`, `oblong`, `diamond`.

Examples of the scoring ideas (full logic in `backend/analysis/face.py`):

- **Oblong** — low `r` (tall face)
- **Round** — high `r`, jaw ≈ cheekbones
- **Square** — jaw ≈ cheekbones ≈ forehead
- **Heart** — forehead wider than jaw (high `fj`)
- **Diamond** — cheekbones widest (`cj` high, `fc` low)
- **Oval** — balanced `r` (~0.65–0.80) with mild cheek > jaw

Multi-face policy: keep the **largest** face by landmark bbox area; set `multiple_faces_warning`.

## Body proportion classification (transparent rules)

Using `shoulder_to_hip = shoulder_width / hip_width`:

| Condition | Category |
|-----------|----------|
| `shoulder_to_hip > 1.10` | `shoulder_dominant` |
| `shoulder_to_hip < 0.90` | `hip_dominant` |
| otherwise | `balanced` |

Threshold constants live in `backend/analysis/proportions.py` (`SHOULDER_DOMINANT_MIN`, `HIP_DOMINANT_MAX`).

This describes **observed image proportions**, not a definitive body type.

## Normalization

Lengths are stored as fractions of **image height** (e.g. `shoulder_width: 0.31`).
Ratios (`shoulder_to_hip`, `torso_to_leg`, …) are unitless.

Do **not** treat these as centimetres. Physical size would need calibration or depth.

## Waist estimate

Pose models do not locate the waist. We estimate:

```text
t = 0.45 along shoulder midpoint → hip midpoint
estimated_waist_width = lerp(shoulder_width, hip_width, t) * 0.92
```

Field name: `estimated_waist_width`. If unreliable, `waist_to_hip` is `null`.

## Multi-person policy

If several people are detected, the pipeline keeps the **highest-confidence** detection that looks like a usable full body, and sets `multiple_people_warning`. Prefer a single person in frame.

## Models

- **Body:** Ultralytics pretrained YOLO Pose (`yolo11n-pose.pt`, downloaded on first run).
- **Face:** MediaPipe Face Landmarker (Stage 3). No custom training.
