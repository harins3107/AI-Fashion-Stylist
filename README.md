# AI Fashion Stylist

Full-stack AI-powered personal fashion stylist platform combining computer-vision personal analysis, CIELAB skin-tone colorimetry, virtual try-on, multi-retailer shopping intelligence, outfit matching, and conversational styling backed by Google Gemini (with local Ollama failover) and Supabase.

## Architecture

```text
AI-Fashion-Stylist/
├── backend/                  # FastAPI API, AI providers, CV pipelines, Shopping & Matching engines
│   ├── app.py                # FastAPI application factory (CORS, lifespan, routers)
│   ├── main.py               # ASGI entrypoint (`backend.main:app`) + Personal Analysis CLI
│   ├── ui.py                 # Minimal local web test harness for CV pipelines
│   ├── api/                  # Modular FastAPI routers (health, ai, analysis, matching, shopping, tryon)
│   ├── ai/                   # Central AIModelManager (Gemini primary + Ollama local backup)
│   ├── analysis/             # YOLO Pose body analysis, MediaPipe face & skin tone, Color RF, Virtual Try-On
│   ├── capture/              # OpenCV webcam face/body capture & photo upload validation
│   ├── core/                 # Environment settings, secret redaction, auth & image helpers
│   ├── matching/             # Match My Outfit visual analysis, Outfit Intelligence v2 & feedback store
│   ├── ml/                   # Optional ML inference flags, evaluation scripts, reports & configs
│   ├── schemas/              # Pydantic request/response contracts
│   ├── services/             # Service layer facades for analysis, shopping & virtual try-on
│   ├── shopping/             # Hybrid multi-retailer search (SerpApi + OpenWeb Ninja + catalog fallback)
│   ├── assets/               # Virtual Try-On studio preset models & garments
│   ├── models/               # Pretrained/trained model weights (face_shape_mlp.pt, color_recommender_rf.joblib)
│   ├── scripts/              # Reproducible benchmark & evaluation scripts
│   └── test_*.py             # Automated unit, integration & regression test suites
├── frontend-v2/              # Primary React 19 + TypeScript + Vite 8 + Tailwind v4 web application
│   ├── public/               # Static favicon & Virtual Try-On preset thumbnails
│   └── src/
│       ├── pages/            # Dashboard, My Style, Analysis, Skin Tone, Wardrobe, Stylist, Outfits, Try-On, Shopping, Match Outfit, Settings, Auth
│       ├── components/       # Layout shell (Sidebar, MobileNav, AppShell), UI primitives & shared widgets
│       ├── context/          # Supabase AuthContext
│       ├── services/         # Typed API & Supabase service clients
│       └── types/            # Domain TypeScript interfaces
├── supabase/migrations/      # PostgreSQL schema & RLS migrations
└── reports/                  # Color recommendation, virtual try-on & shopping provider benchmark reports
```

## Quick Start

### 1. Environment Setup

Copy the example environment templates and supply your credentials (never commit real `.env` files):

```powershell
Copy-Item .env.example .env
Copy-Item frontend-v2\.env.example frontend-v2\.env
```

Key environment variables (see `.env.example` for full documentation):
- **Supabase:** `SUPABASE_URL`, `SUPABASE_PUBLISHABLE_KEY` (and `VITE_SUPABASE_URL`, `VITE_SUPABASE_PUBLISHABLE_KEY` in `frontend-v2/.env`)
- **AI Providers:** `GEMINI_API_KEY`, `GEMINI_MODEL`, `OLLAMA_BASE_URL`, `OLLAMA_MODEL`
- **Shopping Providers:** `SERPAPI_API_KEY`, `OPENWEBNINJA_API_KEY`, `SHOPPING_SEARCH_PROVIDER`

### 2. Backend Setup & Run (FastAPI)

```powershell
python -m venv --system-site-packages .venv
.\.venv\Scripts\activate
pip install -r backend\requirements.txt

# Start the FastAPI server on http://127.0.0.1:5000 (Swagger docs at /docs)
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 5000
# Or via CLI:
.\.venv\Scripts\python.exe backend\main.py --mode api
```

Optional ML evaluation/training dependencies are isolated in `backend/ml/requirements-ml.txt`.

### 3. Frontend Setup & Run (`frontend-v2`)

```powershell
cd frontend-v2
npm install
npm run dev
```

The Vite dev server runs on `http://localhost:5173` and proxies `/api/*` requests to `http://127.0.0.1:5000`.

## Running Tests & Builds

```powershell
# Backend automated unit & integration suites
.\.venv\Scripts\python.exe -m unittest discover -s backend -p "test_*.py" -v

# Frontend production build & lint
cd frontend-v2
npm run build
npm run lint
```

## Personal Analysis CLI Modes

The computer-vision analysis pipelines can also be invoked directly via CLI:

```powershell
.\.venv\Scripts\python.exe backend\main.py --mode body --image path\to\full_body.jpg
.\.venv\Scripts\python.exe backend\main.py --mode face --image path\to\face.jpg
.\.venv\Scripts\python.exe backend\main.py --mode personal --face-image path\to\face.jpg --body-image path\to\full_body.jpg
.\.venv\Scripts\python.exe backend\main.py --mode scan-personal
```

Pretrained weights downloaded automatically on first run (git-ignored):
- `backend/models/yolo11n-pose.pt` (Ultralytics YOLO Pose)
- `backend/models/face_landmarker.task` (MediaPipe Face Landmarker)
