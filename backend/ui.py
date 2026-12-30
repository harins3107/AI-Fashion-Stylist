"""
AI Fashion Stylist — Minimal Testing UI for Personal Analysis.

Provides a lightweight local web UI to test:
  1. Uploading a face photo
  2. Uploading a full-body photo
  3. Capturing face directly using the camera (browser webcam or OpenCV guide)
  4. Capturing full body directly using the camera (browser webcam or OpenCV guide)
  5. Running the backend Personal Analysis pipeline
  6. Displaying results clearly as separate FACE ANALYSIS and BODY ANALYSIS sections,
     along with readable formatted text and JSON.
"""

from __future__ import annotations

import base64
import json
import socket
import sys
import threading
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import cv2
import numpy as np

BACKEND_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from backend.shopping.env import load_project_env

load_project_env()

from analysis.body import analyze_body
from analysis.face import analyze_face
from analysis.profile import (
    analyze_person,
    build_person_profile,
    format_person_profile,
)
from capture.body_scan import scan_body_from_camera
from capture.face_scan import scan_face_from_camera
from ai.ollama_service import (
    check_ollama_status,
    generate_stylist_chat,
    analyze_garment_image,
    validate_supabase_token,
)
from analysis.virtual_tryon import get_tryon_engine
from analysis.garment_preprocessor import get_garment_preprocessor

TRYON_LOOKS_FILE = BACKEND_ROOT / "output" / "try_on" / "saved_looks.json"


def _load_saved_looks() -> list[dict[str, Any]]:
    if not TRYON_LOOKS_FILE.exists():
        return []
    try:
        with open(TRYON_LOOKS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, list) else []
    except Exception:
        return []


def _save_saved_looks(looks: list[dict[str, Any]]) -> None:
    TRYON_LOOKS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(TRYON_LOOKS_FILE, "w", encoding="utf-8") as f:
        json.dump(looks, f, indent=2)


def _bgr_to_data_url(bgr: np.ndarray | None) -> str | None:
    if bgr is None:
        return None
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        return None
    b64 = base64.b64encode(buf).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _data_url_to_bgr(data_url: str | None) -> np.ndarray | None:
    if not data_url or not isinstance(data_url, str):
        return None
    if "," in data_url:
        _, encoded = data_url.split(",", 1)
    else:
        encoded = data_url
    try:
        raw = base64.b64decode(encoded)
        arr = np.frombuffer(raw, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except Exception:
        return None


def _file_to_data_url(path: Path | str | None) -> str | None:
    if not path:
        return None
    p = Path(path)
    if not p.exists() or not p.is_file():
        return None
    img = cv2.imread(str(p))
    return _bgr_to_data_url(img)


def find_free_port(start_port: int = 5000, max_port: int = 5050) -> int:
    for port in range(start_port, max_port + 1):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return start_port


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>AI Fashion Stylist — Personal Analysis Test UI</title>
  <style>
    :root {
      --bg: #0f1117;
      --card-bg: #1a1d27;
      --border: #2a2e3d;
      --text: #e6edf3;
      --text-dim: #8b949e;
      --accent: #58a6ff;
      --accent-hover: #1f6feb;
      --green: #2ea043;
      --green-bg: #0d2816;
      --yellow: #d29922;
      --red: #f85149;
      --radius: 8px;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
      padding: 24px;
    }
    .container { max-width: 1200px; margin: 0 auto; }
    header {
      margin-bottom: 24px;
      padding-bottom: 16px;
      border-bottom: 1px solid var(--border);
    }
    h1 { font-size: 1.8rem; font-weight: 600; color: #fff; margin-bottom: 4px; }
    p.subtitle { color: var(--text-dim); font-size: 0.95rem; }
    
    .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; margin-bottom: 24px; }
    @media (max-width: 768px) { .grid { grid-template-columns: 1fr; } }

    .card {
      background: var(--card-bg);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 18px;
    }
    .card-title {
      font-size: 1.1rem;
      font-weight: 600;
      margin-bottom: 12px;
      display: flex;
      align-items: center;
      justify-content: space-between;
    }
    .badge {
      font-size: 0.75rem;
      padding: 2px 8px;
      border-radius: 12px;
      background: var(--border);
      color: var(--text);
      font-weight: 500;
    }
    .badge.ready { background: var(--green-bg); color: var(--green); border: 1px solid var(--green); }
    .badge.warning { background: #3d2a0d; color: var(--yellow); border: 1px solid var(--yellow); }

    .actions-row { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; }
    button, label.btn-file {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 6px;
      padding: 7px 14px;
      font-size: 0.85rem;
      font-weight: 500;
      border-radius: 6px;
      border: 1px solid var(--border);
      background: #21262d;
      color: var(--text);
      cursor: pointer;
      transition: all 0.15s ease;
      text-decoration: none;
    }
    button:hover, label.btn-file:hover {
      background: #30363d;
      border-color: #8b949e;
    }
    button.primary {
      background: #238636;
      border-color: #2ea043;
      color: #fff;
      font-weight: 600;
    }
    button.primary:hover { background: #2ea043; }
    button.accent {
      background: #1f6feb;
      border-color: #388bfd;
      color: #fff;
    }
    button.accent:hover { background: #388bfd; }
    button:disabled { opacity: 0.5; cursor: not-allowed; }
    input[type="file"] { display: none; }

    .preview-box {
      width: 100%;
      height: 240px;
      background: #0d1117;
      border: 2px dashed var(--border);
      border-radius: 6px;
      display: flex;
      align-items: center;
      justify-content: center;
      overflow: hidden;
      position: relative;
    }
    .preview-box img {
      max-width: 100%;
      max-height: 100%;
      object-fit: contain;
    }
    .preview-placeholder {
      color: var(--text-dim);
      font-size: 0.85rem;
      text-align: center;
      padding: 12px;
    }

    /* Webcam Modal/Section */
    #camera-modal {
      display: none;
      position: fixed;
      top: 0; left: 0; right: 0; bottom: 0;
      background: rgba(0,0,0,0.85);
      z-index: 1000;
      align-items: center;
      justify-content: center;
    }
    #camera-modal.active { display: flex; }
    .camera-dialog {
      background: var(--card-bg);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 20px;
      width: 90%;
      max-width: 640px;
      text-align: center;
    }
    #webcam-video {
      width: 100%;
      max-height: 380px;
      background: #000;
      border-radius: 6px;
      margin-bottom: 16px;
      object-fit: cover;
    }

    /* Control bar */
    .run-bar {
      background: var(--card-bg);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 16px 20px;
      margin-bottom: 24px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      flex-wrap: wrap;
      gap: 12px;
    }
    .run-bar-info { color: var(--text-dim); font-size: 0.9rem; }
    .run-bar-buttons { display: flex; gap: 10px; }

    /* Results */
    #results-area { display: none; }
    #results-area.visible { display: block; }
    .status-banner {
      background: #161b22;
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 12px 16px;
      margin-bottom: 20px;
      display: flex;
      align-items: center;
      justify-content: space-between;
    }
    .metrics-table {
      width: 100%;
      border-collapse: collapse;
      margin-top: 10px;
      font-size: 0.85rem;
    }
    .metrics-table th, .metrics-table td {
      padding: 6px 10px;
      text-align: left;
      border-bottom: 1px solid #262c36;
    }
    .metrics-table th { color: var(--text-dim); font-weight: 500; }
    .metrics-table td:last-child { text-align: right; font-family: monospace; }
    
    .tab-bar {
      display: flex;
      gap: 8px;
      margin-top: 24px;
      margin-bottom: 12px;
      border-bottom: 1px solid var(--border);
      padding-bottom: 8px;
    }
    .tab-btn {
      background: transparent;
      border: none;
      color: var(--text-dim);
      padding: 6px 12px;
      font-size: 0.9rem;
    }
    .tab-btn.active {
      color: #fff;
      font-weight: 600;
      border-bottom: 2px solid var(--accent);
      border-radius: 0;
    }
    pre.code-block {
      background: #0d1117;
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 14px;
      font-size: 0.8rem;
      font-family: Consolas, monospace;
      color: #c9d1d9;
      overflow-x: auto;
      max-height: 480px;
    }
    .loading-spinner {
      display: none;
      gap: 8px;
      align-items: center;
      color: var(--accent);
      font-size: 0.9rem;
    }
    .loading-spinner.active { display: inline-flex; }
    .spinner {
      width: 16px; height: 16px;
      border: 2px solid var(--accent);
      border-top-color: transparent;
      border-radius: 50%;
      animation: spin 0.8s linear infinite;
    }
    @keyframes spin { to { transform: rotate(360deg); } }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <h1>AI Fashion Stylist — Personal Analysis Test UI</h1>
      <p class="subtitle">Minimal test harness for Face Analysis + Body Analysis pipelines</p>
    </header>

    <!-- INPUT ROW -->
    <div class="grid">
      <!-- FACE CARD -->
      <div class="card">
        <div class="card-title">
          <span>Face Photo</span>
          <span id="face-badge" class="badge">No image</span>
        </div>
        <div class="actions-row">
          <label class="btn-file">
            Upload File
            <input type="file" id="face-file" accept="image/*" onchange="handleFileUpload('face', event)">
          </label>
          <button type="button" onclick="startWebcam('face')">Webcam Snapshot</button>
          <button type="button" onclick="triggerOpenCVCamera('face')">Desktop Camera</button>
          <button type="button" onclick="loadSample('face', 'portrait')">Sample (Portrait)</button>
          <button type="button" onclick="loadSample('face', 'lena')">Sample (Lena)</button>
        </div>
        <div class="preview-box" id="face-preview-box">
          <div class="preview-placeholder" id="face-placeholder">Upload or capture a face photo</div>
          <img id="face-preview-img" style="display:none;" alt="Face preview">
        </div>
      </div>

      <!-- BODY CARD -->
      <div class="card">
        <div class="card-title">
          <span>Full Body Photo</span>
          <span id="body-badge" class="badge">No image</span>
        </div>
        <div class="actions-row">
          <label class="btn-file">
            Upload File
            <input type="file" id="body-file" accept="image/*" onchange="handleFileUpload('body', event)">
          </label>
          <button type="button" onclick="startWebcam('body')">Webcam Snapshot</button>
          <button type="button" onclick="triggerOpenCVCamera('body')">Desktop Camera</button>
          <button type="button" onclick="loadSample('body', 'standing_sample')">Sample (Standing)</button>
          <button type="button" onclick="loadSample('body', 'sample_fullbody')">Sample (Group)</button>
        </div>
        <div class="preview-box" id="body-preview-box">
          <div class="preview-placeholder" id="body-placeholder">Upload or capture a full body photo</div>
          <img id="body-preview-img" style="display:none;" alt="Body preview">
        </div>
      </div>
    </div>

    <!-- EXECUTION BAR -->
    <div class="run-bar">
      <div class="run-bar-info">
        <span id="selection-summary">Select at least one image (face or body) to begin analysis.</span>
      </div>
      <div class="run-bar-buttons">
        <div id="loading" class="loading-spinner">
          <div class="spinner"></div>
          <span id="loading-msg">Analyzing...</span>
        </div>
        <button type="button" onclick="clearAll()">Clear</button>
        <button type="button" onclick="runAnalysis('face')" id="btn-face-only" disabled>Analyze Face Only</button>
        <button type="button" onclick="runAnalysis('body')" id="btn-body-only" disabled>Analyze Body Only</button>
        <button type="button" class="primary" onclick="runAnalysis('both')" id="btn-analyze-both" disabled>Run Personal Analysis (Both)</button>
      </div>
    </div>

    <!-- RESULTS SECTION -->
    <div id="results-area">
      <div class="status-banner" id="status-banner">
        <div>
          <strong id="res-completeness">Completeness: Complete</strong> — 
          <span id="res-overall-status">Person Detected</span>
        </div>
        <div id="res-sources" style="font-size: 0.85rem; color: var(--text-dim);"></div>
      </div>

      <div class="grid">
        <!-- SEPARATE SECTION 1: FACE ANALYSIS -->
        <div class="card" id="face-result-card">
          <div class="card-title">
            <span>[SECTION 1] FACE ANALYSIS</span>
            <span id="face-res-badge" class="badge"></span>
          </div>
          <div id="face-res-body">
            <div style="margin-bottom: 12px;">
              <div><strong>Face Shape:</strong> <span id="face-shape-cat" style="color:var(--accent); font-weight:600;"></span> (<span id="face-shape-conf"></span>)</div>
            </div>
            <div class="preview-box" style="height: 220px; margin-bottom: 12px;">
              <img id="face-annotated-img" style="display:none;" alt="Annotated face">
              <div id="face-annotated-ph" class="preview-placeholder">No annotated face image</div>
            </div>
            <table class="metrics-table" id="face-metrics-table">
              <thead><tr><th>Facial Metric / Ratio</th><th>Value</th></tr></thead>
              <tbody id="face-metrics-tbody"></tbody>
            </table>
          </div>
        </div>

        <!-- SEPARATE SECTION 2: BODY ANALYSIS -->
        <div class="card" id="body-result-card">
          <div class="card-title">
            <span>[SECTION 2] BODY ANALYSIS</span>
            <span id="body-res-badge" class="badge"></span>
          </div>
          <div id="body-res-body">
            <div style="margin-bottom: 12px;">
              <div><strong>Proportions:</strong> <span id="body-prop-cat" style="color:var(--accent); font-weight:600;"></span> (<span id="body-prop-conf"></span>)</div>
            </div>
            <div class="preview-box" style="height: 220px; margin-bottom: 12px;">
              <img id="body-annotated-img" style="display:none;" alt="Annotated body">
              <div id="body-annotated-ph" class="preview-placeholder">No annotated body image</div>
            </div>
            <table class="metrics-table" id="body-metrics-table">
              <thead><tr><th>Body Metric / Ratio</th><th>Value</th></tr></thead>
              <tbody id="body-metrics-tbody"></tbody>
            </table>
          </div>
        </div>
      </div>

      <!-- TABS FOR TEXT AND JSON -->
      <div class="tab-bar">
        <button type="button" class="tab-btn active" onclick="switchTab('text')">Formatted Text Report</button>
        <button type="button" class="tab-btn" onclick="switchTab('json')">Raw Profile JSON</button>
      </div>
      <div id="tab-text">
        <pre class="code-block" id="formatted-text-pre"></pre>
      </div>
      <div id="tab-json" style="display:none;">
        <pre class="code-block" id="raw-json-pre"></pre>
      </div>
    </div>
  </div>

  <!-- IN-BROWSER WEBCAM MODAL -->
  <div id="camera-modal">
    <div class="camera-dialog">
      <h3 style="margin-bottom: 12px;">Capture from Webcam (<span id="cam-target-label">Face</span>)</h3>
      <video id="webcam-video" autoplay playsinline></video>
      <div class="actions-row" style="justify-content: center;">
        <button type="button" class="primary" onclick="snapWebcam()">Take Photo</button>
        <button type="button" onclick="stopWebcam()">Cancel</button>
      </div>
    </div>
  </div>

  <canvas id="hidden-canvas" style="display:none;"></canvas>

  <script>
    let state = {
      faceDataUrl: null,
      bodyDataUrl: null,
      activeCamTarget: null,
      camStream: null
    };

    function updateControls() {
      const hasFace = !!state.faceDataUrl;
      const hasBody = !!state.bodyDataUrl;

      document.getElementById('btn-face-only').disabled = !hasFace;
      document.getElementById('btn-body-only').disabled = !hasBody;
      document.getElementById('btn-analyze-both').disabled = !(hasFace || hasBody);

      document.getElementById('face-badge').textContent = hasFace ? 'Ready' : 'No image';
      document.getElementById('face-badge').className = hasFace ? 'badge ready' : 'badge';

      document.getElementById('body-badge').textContent = hasBody ? 'Ready' : 'No image';
      document.getElementById('body-badge').className = hasBody ? 'badge ready' : 'badge';

      const summary = document.getElementById('selection-summary');
      if (hasFace && hasBody) {
        summary.textContent = 'Both Face & Body images ready for Personal Analysis.';
      } else if (hasFace) {
        summary.textContent = 'Face image ready. You can add a body photo or analyze face only.';
      } else if (hasBody) {
        summary.textContent = 'Body image ready. You can add a face photo or analyze body only.';
      } else {
        summary.textContent = 'Select at least one image (face or body) to begin analysis.';
      }
    }

    function setImage(kind, dataUrl) {
      if (kind === 'face') {
        state.faceDataUrl = dataUrl;
        const img = document.getElementById('face-preview-img');
        const ph = document.getElementById('face-placeholder');
        if (dataUrl) {
          img.src = dataUrl;
          img.style.display = 'block';
          ph.style.display = 'none';
        } else {
          img.style.display = 'none';
          ph.style.display = 'block';
        }
      } else {
        state.bodyDataUrl = dataUrl;
        const img = document.getElementById('body-preview-img');
        const ph = document.getElementById('body-placeholder');
        if (dataUrl) {
          img.src = dataUrl;
          img.style.display = 'block';
          ph.style.display = 'none';
        } else {
          img.style.display = 'none';
          ph.style.display = 'block';
        }
      }
      updateControls();
    }

    function handleFileUpload(kind, event) {
      const file = event.target.files[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = e => setImage(kind, e.target.result);
      reader.readAsDataURL(file);
      event.target.value = '';
    }

    async function loadSample(kind, sampleName) {
      setLoading(true, `Loading sample ${sampleName}...`);
      try {
        const res = await fetch(`/api/sample?name=${encodeURIComponent(sampleName)}&kind=${kind}`);
        const data = await res.json();
        if (data.ok && data.data_url) {
          setImage(kind, data.data_url);
        } else {
          alert('Could not load sample: ' + (data.error || 'unknown error'));
        }
      } catch (err) {
        alert('Sample error: ' + err.message);
      } finally {
        setLoading(false);
      }
    }

    async function triggerOpenCVCamera(kind) {
      setLoading(true, `Opening desktop OpenCV camera for ${kind} scan (press SPACE in camera window to capture)...`);
      try {
        const res = await fetch('/api/capture-desktop', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({ kind })
        });
        const data = await res.json();
        if (data.ok && data.data_url) {
          setImage(kind, data.data_url);
        } else {
          alert('Camera scan: ' + (data.message || 'Cancelled or failed'));
        }
      } catch (err) {
        alert('Desktop camera error: ' + err.message);
      } finally {
        setLoading(false);
      }
    }

    async function startWebcam(kind) {
      state.activeCamTarget = kind;
      document.getElementById('cam-target-label').textContent = kind.toUpperCase();
      try {
        const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 1280, height: 720 } });
        state.camStream = stream;
        const video = document.getElementById('webcam-video');
        video.srcObject = stream;
        document.getElementById('camera-modal').classList.add('active');
      } catch (err) {
        alert('Could not access webcam in browser: ' + err.message + '\\nYou can use the "Desktop Camera" button instead.');
      }
    }

    function snapWebcam() {
      if (!state.camStream) return;
      const video = document.getElementById('webcam-video');
      const canvas = document.getElementById('hidden-canvas');
      canvas.width = video.videoWidth || 640;
      canvas.height = video.videoHeight || 480;
      const ctx = canvas.getContext('2d');
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      const dataUrl = canvas.toDataURL('image/jpeg', 0.9);
      setImage(state.activeCamTarget, dataUrl);
      stopWebcam();
    }

    function stopWebcam() {
      if (state.camStream) {
        state.camStream.getTracks().forEach(t => t.stop());
        state.camStream = null;
      }
      document.getElementById('camera-modal').classList.remove('active');
    }

    function clearAll() {
      setImage('face', null);
      setImage('body', null);
      document.getElementById('results-area').classList.remove('visible');
    }

    function setLoading(active, msg = 'Analyzing...') {
      const el = document.getElementById('loading');
      document.getElementById('loading-msg').textContent = msg;
      if (active) el.classList.add('active'); else el.classList.remove('active');
    }

    async function runAnalysis(scope) {
      setLoading(true, 'Running analysis pipeline...');
      const payload = {
        face_image: (scope === 'both' || scope === 'face') ? state.faceDataUrl : null,
        body_image: (scope === 'both' || scope === 'body') ? state.bodyDataUrl : null,
      };

      try {
        const res = await fetch('/api/analyze', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify(payload)
        });
        const data = await res.json();
        if (data.ok) {
          renderResults(data);
        } else {
          alert('Analysis failed: ' + (data.error || 'unknown'));
        }
      } catch (err) {
        alert('Network/server error: ' + err.message);
      } finally {
        setLoading(false);
      }
    }

    function renderResults(data) {
      const profile = data.profile;
      document.getElementById('results-area').classList.add('visible');

      // Banner
      const comp = profile.completeness || {};
      let compStr = 'Incomplete';
      if (comp.complete) compStr = 'Complete (Face + Body)';
      else if (comp.has_face) compStr = 'Face Only';
      else if (comp.has_body) compStr = 'Body Only';
      document.getElementById('res-completeness').textContent = 'Completeness: ' + compStr;
      document.getElementById('res-overall-status').textContent = profile.person_detected ? 'Person Detected' : 'No Person Detected';
      document.getElementById('res-sources').textContent = `Sources: Face [${profile.sources?.face || 'none'}] | Body [${profile.sources?.body || 'none'}]`;

      // FACE SECTION
      const face = profile.face_analysis;
      const faceCard = document.getElementById('face-result-card');
      const faceTbody = document.getElementById('face-metrics-tbody');
      faceTbody.innerHTML = '';

      if (face && face.face_detected) {
        document.getElementById('face-res-badge').textContent = 'Detected';
        document.getElementById('face-res-badge').className = 'badge ready';
        const shape = face.face_shape || {};
        document.getElementById('face-shape-cat').textContent = (shape.category || 'unknown').toUpperCase();
        document.getElementById('face-shape-conf').textContent = `Confidence: ${(shape.confidence * 100).toFixed(1)}%`;

        if (data.face_annotated_url) {
          document.getElementById('face-annotated-img').src = data.face_annotated_url;
          document.getElementById('face-annotated-img').style.display = 'block';
          document.getElementById('face-annotated-ph').style.display = 'none';
        }

        const m = face.measurements || {};
        const rows = [
          ['Face Width (norm)', m.face_width],
          ['Forehead Width (norm)', m.forehead_width],
          ['Cheekbone Width (norm)', m.cheekbone_width],
          ['Jaw Width (norm)', m.jaw_width],
          ['Chin / Jaw Depth', m.chin_jaw_proportion],
          ['Width / Height Ratio', m.width_height_ratio],
          ['Forehead-to-Jaw Ratio', m.forehead_to_jaw],
          ['Cheekbone-to-Jaw Ratio', m.cheekbone_to_jaw],
          ['Forehead-to-Cheek Ratio', m.forehead_to_cheekbone]
        ];

        const st = face.skin_tone;
        if (st && st.success) {
          const ita = st.individual_typology_angle || {};
          const rgb = st.representative_rgb || {};
          const und = st.undertone || {};
          rows.push(['Skin Tone Category (ITA°)', `${ita.category} (${ita.ita_deg}°)`]);
          rows.push(['Visible Skin Hex', `<span style="display:inline-block;width:14px;height:14px;border-radius:2px;vertical-align:middle;margin-right:6px;background:${rgb.hex};border:1px solid #777;"></span>${rgb.hex}`]);
          rows.push(['Indicative Undertone', und.indicative_undertone]);
        }

        const hp = shape.head_pose;
        if (hp) {
          rows.push(['Head Orientation', `Pitch: ${hp.pitch_deg}°, Yaw: ${hp.yaw_deg}° (${hp.frontal ? 'Frontal' : 'Turned'})`]);
        }

        rows.forEach(([k, v]) => {
          if (v !== undefined && v !== null) {
            faceTbody.innerHTML += `<tr><td>${k}</td><td>${typeof v === 'number' ? v.toFixed(4) : v}</td></tr>`;
          }
        });
      } else {
        document.getElementById('face-res-badge').textContent = face ? 'Not Detected' : 'Not Provided';
        document.getElementById('face-res-badge').className = 'badge warning';
        document.getElementById('face-shape-cat').textContent = 'N/A';
        document.getElementById('face-shape-conf').textContent = face?.error || 'No face image provided';
        document.getElementById('face-annotated-img').style.display = 'none';
        document.getElementById('face-annotated-ph').style.display = 'block';
      }

      // BODY SECTION
      const body = profile.body_analysis;
      const bodyCard = document.getElementById('body-result-card');
      const bodyTbody = document.getElementById('body-metrics-tbody');
      bodyTbody.innerHTML = '';

      if (body && body.person_detected) {
        document.getElementById('body-res-badge').textContent = 'Detected';
        document.getElementById('body-res-badge').className = 'badge ready';
        const prop = body.proportion_analysis || {};
        const pCat = (prop.category || 'unknown').replace('_', ' ').toUpperCase();
        const silCat = (prop.silhouette_category || prop.category || 'unknown').replace('_', ' ').toUpperCase();
        document.getElementById('body-prop-cat').textContent = silCat;
        document.getElementById('body-prop-conf').textContent = `Confidence: ${(prop.confidence * 100).toFixed(1)}% (Legacy: ${pCat})`;

        if (data.body_annotated_url) {
          document.getElementById('body-annotated-img').src = data.body_annotated_url;
          document.getElementById('body-annotated-img').style.display = 'block';
          document.getElementById('body-annotated-ph').style.display = 'none';
        }

        const bm = body.measurements || {};
        const br = body.ratios || {};
        const rows = [
          ['Fashion Silhouette', silCat],
          ['Dominant Proportions', pCat],
          ['Pose Confidence', (body.pose_confidence * 100).toFixed(1) + '%'],
          ['Calibrated Shoulder-to-Hip', br.visual_shoulder_to_hip || br.shoulder_to_hip],
          ['Skeletal Shoulder-to-Hip', br.skeletal_shoulder_to_hip],
          ['Torso-to-Leg Ratio', br.torso_to_leg],
          ['Waist-to-Hip Ratio (Est.)', br.waist_to_hip],
          ['Leg-to-Body Ratio', br.leg_to_body],
          ['Shoulder Width (norm)', bm.shoulder_width],
          ['Hip Width (norm)', bm.hip_width],
          ['Torso Length (norm)', bm.torso_length],
          ['Leg Length (norm)', bm.leg_length],
          ['Waist Width (Est.)', bm.estimated_waist_width]
        ];
        rows.forEach(([k, v]) => {
          if (v !== undefined && v !== null) {
            bodyTbody.innerHTML += `<tr><td>${k}</td><td>${typeof v === 'number' ? v.toFixed(4) : v}</td></tr>`;
          }
        });
      } else {
        document.getElementById('body-res-badge').textContent = body ? 'Not Detected' : 'Not Provided';
        document.getElementById('body-res-badge').className = 'badge warning';
        document.getElementById('body-prop-cat').textContent = 'N/A';
        document.getElementById('body-prop-conf').textContent = body?.error || 'No full body image provided';
        document.getElementById('body-annotated-img').style.display = 'none';
        document.getElementById('body-annotated-ph').style.display = 'block';
      }

      // Text and JSON tabs
      document.getElementById('formatted-text-pre').textContent = data.formatted_text || '';
      document.getElementById('raw-json-pre').textContent = JSON.stringify(profile, null, 2);
    }

    function switchTab(tab) {
      const btns = document.querySelectorAll('.tab-btn');
      btns.forEach(b => b.classList.remove('active'));
      if (tab === 'text') {
        btns[0].classList.add('active');
        document.getElementById('tab-text').style.display = 'block';
        document.getElementById('tab-json').style.display = 'none';
      } else {
        btns[1].classList.add('active');
        document.getElementById('tab-text').style.display = 'none';
        document.getElementById('tab-json').style.display = 'block';
      }
    }

    updateControls();
  </script>
</body>
</html>
"""


class PersonalAnalysisHandler(BaseHTTPRequestHandler):
    """HTTP handler for the minimal testing UI."""

    def log_message(self, format: str, *args: Any) -> None:
        # Keep console output clean
        pass

    def _send_cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS, DELETE")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type, Accept")

    def do_OPTIONS(self) -> None:
        self.send_response(HTTPStatus.NO_CONTENT)
        self._send_cors_headers()
        self.end_headers()

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path in ("/", "/index.html"):
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self._send_cors_headers()
            self.end_headers()
            self.wfile.write(HTML_PAGE.encode("utf-8"))
            return

        if path == "/api/ai/status":
            from backend.ai.model_manager import get_ai_manager

            status_info = get_ai_manager().get_status()
            self._send_json(status_info)
            return

        if path == "/api/shopping/config":
            from backend.shopping.providers.factory import get_provider_status_info
            from backend.shopping.models import SUPPORTED_RETAILERS, PRODUCT_CATEGORIES
            info = get_provider_status_info()
            self._send_json({
                "ok": True,
                **info,
                "supported_retailers": SUPPORTED_RETAILERS,
                "supported_categories": PRODUCT_CATEGORIES,
            })
            return

        if path == "/api/try-on/presets":
            model_dir = BACKEND_ROOT / "assets" / "tryon_models"
            garment_dir = BACKEND_ROOT / "assets" / "tryon_garments"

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
                    models.append({
                        "id": m["id"],
                        "name": m["name"],
                        "description": m["description"],
                        "tag": m["tag"],
                        "path": f"assets/tryon_models/{m['filename']}",
                        "data_url": _file_to_data_url(p),
                        "thumbnail_url": f"/models/{m['filename']}",
                    })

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
                    garments.append({
                        "id": g["id"],
                        "name": g["name"],
                        "category": g["category"],
                        "tryon_category": g["tryon_category"],
                        "color": g["color"],
                        "colorHex": g["colorHex"],
                        "data_url": _file_to_data_url(p),
                        "thumbnail_url": f"/garments/{g['filename']}",
                    })

            self._send_json({"ok": True, "models": models, "garments": garments})
            return

        if path == "/api/try-on/looks":
            auth_header = self.headers.get("Authorization")
            user = validate_supabase_token(auth_header) if auth_header else None
            user_id = user["id"] if user else "guest"
            all_looks = _load_saved_looks()
            user_looks = [l for l in all_looks if l.get("user_id") == user_id]
            self._send_json({"ok": True, "looks": user_looks})
            return

        if path == "/api/sample":
            query = urllib.parse.parse_qs(parsed.query)
            sample_name = query.get("name", ["portrait"])[0]
            kind = query.get("kind", ["face"])[0]

            folder = BACKEND_ROOT / "test_images" / kind
            candidates = list(folder.glob(f"{sample_name}.*"))
            if not candidates:
                candidates = list(folder.glob("*.jpg")) + list(folder.glob("*.png"))

            if not candidates:
                self._send_json({"ok": False, "error": f"Sample not found: {sample_name}"})
                return

            file_path = candidates[0]
            img = cv2.imread(str(file_path))
            data_url = _bgr_to_data_url(img)
            self._send_json({"ok": True, "name": file_path.name, "data_url": data_url})
            return

        if path == "/api/image":
            query = urllib.parse.parse_qs(parsed.query)
            img_path = query.get("path", [""])[0]
            p = Path(img_path)
            if not p.exists() or not p.is_file():
                self.send_error(HTTPStatus.NOT_FOUND, "Image not found")
                return
            with open(p, "rb") as f:
                content = f.read()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "image/jpeg")
            self._send_cors_headers()
            self.end_headers()
            self.wfile.write(content)
            return

        if path.startswith("/api/"):
            self._send_json({"ok": False, "error": f"API endpoint not found: {path}"}, status=HTTPStatus.NOT_FOUND)
            return

        self.send_error(HTTPStatus.NOT_FOUND, "Endpoint not found")

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        content_length = int(self.headers.get("Content-Length", 0))
        post_data = self.rfile.read(content_length)

        try:
            body = json.loads(post_data.decode("utf-8")) if post_data else {}
        except Exception as e:
            self._send_json({"ok": False, "error": f"Invalid JSON payload: {e}"}, status=HTTPStatus.BAD_REQUEST)
            return

        if path == "/api/try-on/prepare-garment":
            garment_image = body.get("image") or body.get("garment_image") or body.get("image_data_url")
            category = body.get("category", "upper_body")
            name = body.get("name", "Uploaded Garment")

            if not garment_image:
                self._send_json(
                    {"ok": False, "error_code": "MISSING_IMAGE", "error": "Garment image is required."},
                    status=HTTPStatus.BAD_REQUEST,
                )
                return

            try:
                bgr = _data_url_to_bgr(garment_image)
                if bgr is None:
                    p = Path(garment_image)
                    if p.exists() and p.is_file():
                        bgr = cv2.imread(str(p))

                if bgr is None:
                    self._send_json(
                        {"ok": False, "error_code": "DECODE_ERROR", "error": "Could not decode garment image."},
                        status=HTTPStatus.BAD_REQUEST,
                    )
                    return

                preprocessor = get_garment_preprocessor()
                prep_result = preprocessor.prepare_garment(
                    bgr,
                    declared_category=category,
                    garment_name=name,
                    save_asset=True,
                )
                self._send_json(prep_result)
            except Exception as e:
                self._send_json(
                    {"ok": False, "error": f"Garment preparation error: {str(e)}"},
                    status=HTTPStatus.INTERNAL_SERVER_ERROR,
                )
            return

        if path == "/api/try-on/execute":
            auth_header = self.headers.get("Authorization")
            user = validate_supabase_token(auth_header) if auth_header else None
            user_id = user["id"] if user else None

            person_image = body.get("person_image") or body.get("person")
            garment_image = body.get("garment_image") or body.get("garment")
            bottom_image = body.get("bottom_image") or body.get("bottom")
            category = body.get("category", "upper_body")
            wardrobe_item_id = body.get("wardrobe_item_id")

            if not person_image:
                self._send_json(
                    {"ok": False, "error_code": "MISSING_PERSON", "error": "Please provide a reference person photo."},
                    status=HTTPStatus.BAD_REQUEST
                )
                return

            if not garment_image:
                self._send_json(
                    {"ok": False, "error_code": "MISSING_GARMENT", "error": "Please select a clothing item to try on."},
                    status=HTTPStatus.BAD_REQUEST
                )
                return

            try:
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
                    self._send_json(res, status=HTTPStatus.BAD_REQUEST)
                    return

                if wardrobe_item_id:
                    res["wardrobe_item_id"] = wardrobe_item_id

                self._send_json(res)
            except Exception as e:
                self._send_json(
                    {"ok": False, "error": f"Virtual try-on execution error: {str(e)}"},
                    status=HTTPStatus.INTERNAL_SERVER_ERROR
                )
            return

        if path == "/api/try-on/save-look":
            auth_header = self.headers.get("Authorization")
            user = validate_supabase_token(auth_header) if auth_header else None
            user_id = user["id"] if user else "guest"

            look_name = body.get("name", "Curated Look")
            items = body.get("items", [])
            result_data_url = body.get("result_data_url")
            person_data_url = body.get("person_data_url")

            import uuid
            import time
            look_id = body.get("id") or f"look-{uuid.uuid4().hex[:10]}"
            new_look = {
                "id": look_id,
                "user_id": user_id,
                "name": look_name,
                "items": items,
                "result_data_url": result_data_url,
                "person_data_url": person_data_url,
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }

            all_looks = _load_saved_looks()
            all_looks = [l for l in all_looks if l.get("id") != look_id]
            all_looks.insert(0, new_look)
            _save_saved_looks(all_looks)

            self._send_json({"ok": True, "look": new_look})
            return

        if path == "/api/try-on/delete-look":
            auth_header = self.headers.get("Authorization")
            user = validate_supabase_token(auth_header) if auth_header else None
            user_id = user["id"] if user else "guest"

            look_id = body.get("look_id") or body.get("id")
            if not look_id:
                self._send_json({"ok": False, "error": "look_id is required"}, status=HTTPStatus.BAD_REQUEST)
                return

            all_looks = _load_saved_looks()
            remaining = [l for l in all_looks if not (l.get("id") == look_id and (l.get("user_id") == user_id or user_id == "guest"))]
            _save_saved_looks(remaining)

            self._send_json({"ok": True, "deleted_id": look_id})
            return

        if path == "/api/ai/stylist/chat":
            auth_header = self.headers.get("Authorization")
            user = validate_supabase_token(auth_header)
            if not user:
                self._send_json(
                    {
                        "ok": False,
                        "error_code": "UNAUTHORIZED",
                        "error": "Authentication required. Please sign in to consult the AI Stylist.",
                    },
                    status=HTTPStatus.UNAUTHORIZED,
                )
                return

            messages = body.get("messages", [])
            user_context = body.get("user_context", {})
            model_override = body.get("model")

            if not messages or not isinstance(messages, list):
                self._send_json(
                    {"ok": False, "error": "Field 'messages' must be a non-empty array."},
                    status=HTTPStatus.BAD_REQUEST,
                )
                return

            from backend.ai.features import run_stylist_chat

            res = run_stylist_chat(
                messages=messages,
                user_context=user_context,
                model_override=model_override,
            )
            if not res.get("ok"):
                err_code = res.get("error_code", "")
                if res.get("error_category") == "auth_error" or err_code in ("AI_AUTH_ERROR", "GEMINI_AUTH_ERROR"):
                    status_code = HTTPStatus.BAD_GATEWAY
                elif err_code in ("OLLAMA_UNREACHABLE", "AI_ALL_PROVIDERS_FAILED", "PROVIDER_UNCONFIGURED"):
                    status_code = HTTPStatus.SERVICE_UNAVAILABLE
                else:
                    status_code = HTTPStatus.BAD_REQUEST
                self._send_json(res, status=status_code)
                return

            self._send_json(res)
            return

        if path == "/api/ai/wardrobe/analyze-garment":
            auth_header = self.headers.get("Authorization")
            user = validate_supabase_token(auth_header)
            if not user:
                self._send_json(
                    {
                        "ok": False,
                        "error_code": "UNAUTHORIZED",
                        "error": "Authentication required. Please sign in to analyze wardrobe garments.",
                    },
                    status=HTTPStatus.UNAUTHORIZED,
                )
                return

            img_data_url = body.get("image") or body.get("image_data_url")
            filename = body.get("filename")

            if not img_data_url or not isinstance(img_data_url, str):
                self._send_json(
                    {"ok": False, "error": "No garment image provided. Pass a base64 or data URL in 'image'."},
                    status=HTTPStatus.BAD_REQUEST,
                )
                return

            from backend.ai.features import run_garment_analysis

            mime_type = "image/jpeg"
            if "," in img_data_url:
                header, b64_part = img_data_url.split(",", 1)
                if header.startswith("data:") and ";" in header:
                    extracted = header[5:].split(";", 1)[0].strip()
                    if extracted:
                        mime_type = extracted
            else:
                b64_part = img_data_url

            try:
                raw_bytes = base64.b64decode(b64_part)
            except Exception as e:
                self._send_json(
                    {"ok": False, "error": f"Invalid base64 image data: {e}"},
                    status=HTTPStatus.BAD_REQUEST,
                )
                return

            res = run_garment_analysis(
                image_bytes=raw_bytes,
                filename=filename,
                image_mime_type=mime_type,
            )
            if not res.get("ok"):
                err_code = res.get("error_code", "")
                if res.get("error_category") == "auth_error" or err_code in ("AI_AUTH_ERROR", "GEMINI_AUTH_ERROR"):
                    status_code = HTTPStatus.BAD_GATEWAY
                elif err_code in ("OLLAMA_UNREACHABLE", "AI_ALL_PROVIDERS_FAILED", "PROVIDER_UNCONFIGURED"):
                    status_code = HTTPStatus.SERVICE_UNAVAILABLE
                else:
                    status_code = HTTPStatus.BAD_REQUEST
                self._send_json(res, status=status_code)
                return

            self._send_json(res)
            return

        if path == "/api/capture-desktop":
            kind = body.get("kind", "face")
            try:
                if kind == "face":
                    scan = scan_face_from_camera()
                else:
                    scan = scan_body_from_camera()

                if scan.captured and scan.image_bgr is not None:
                    data_url = _bgr_to_data_url(scan.image_bgr)
                    self._send_json({"ok": True, "data_url": data_url, "message": scan.message})
                else:
                    self._send_json({"ok": False, "message": scan.message or "Capture cancelled."})
            except Exception as e:
                self._send_json({"ok": False, "error": str(e)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        if path == "/api/skin-tone":
            face_data_url = body.get("face_image") or body.get("image")
            face_bgr = _data_url_to_bgr(face_data_url)
            if face_bgr is None:
                self._send_json(
                    {"ok": False, "error": "Please provide a valid face photo in JPG/PNG/WEBP format."},
                    status=HTTPStatus.BAD_REQUEST,
                )
                return

            try:
                res = analyze_face(face_bgr)
                st = res.get("skin_tone") or {}
                if not st.get("success"):
                    self._send_json({
                        "ok": False,
                        "error": st.get("error") or res.get("error") or "Could not detect facial skin region for tone analysis.",
                        "quality": res.get("quality"),
                    })
                    return

                self._send_json({
                    "ok": True,
                    "skin_tone": st,
                    "face_shape": res.get("face_shape"),
                    "quality": res.get("quality"),
                })
            except Exception as e:
                self._send_json({"ok": False, "error": f"Skin tone analysis error: {e}"}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        if path == "/api/shopping/search":
            from backend.shopping.models import ShoppingFilter, UserProfileContext
            from backend.shopping.service import search_and_rank_products, fetch_user_profile_context_from_supabase

            try:
                min_price = (
                    float(body["min_price"])
                    if body.get("min_price") not in (None, "")
                    else None
                )
                max_price = (
                    float(body["max_price"])
                    if body.get("max_price") not in (None, "")
                    else None
                )
                limit = int(body.get("limit", 24))
            except (TypeError, ValueError):
                self._send_json(
                    {"ok": False, "error": "Invalid numeric value for min_price, max_price, or limit."},
                    status=HTTPStatus.BAD_REQUEST,
                )
                return

            raw_retailers = body.get("retailers")
            if raw_retailers is not None and not isinstance(raw_retailers, list):
                self._send_json(
                    {"ok": False, "error": "Field 'retailers' must be an array of retailer IDs."},
                    status=HTTPStatus.BAD_REQUEST,
                )
                return

            filter_params = ShoppingFilter(
                query=body.get("query"),
                category=body.get("category") or "all",
                retailer_id=body.get("retailer_id") or "all",
                retailers=[str(r) for r in raw_retailers] if raw_retailers else None,
                color=body.get("color"),
                min_price=min_price,
                max_price=max_price,
                limit=max(1, min(limit, 60)),
            )

            auth_header = self.headers.get("Authorization")
            user_context = None

            # 1. If client provided explicit user_context, parse it
            raw_ctx = body.get("user_context")
            if raw_ctx and isinstance(raw_ctx, dict):
                user_context = UserProfileContext(
                    user_id=raw_ctx.get("user_id"),
                    skin_tone_category=raw_ctx.get("skin_tone_category"),
                    undertone_code=raw_ctx.get("undertone_code"),
                    palette_name=raw_ctx.get("palette_name"),
                    palette_core_colors=raw_ctx.get("palette_core_colors") or [],
                    palette_avoid_colors=raw_ctx.get("palette_avoid_colors") or [],
                    face_shape=raw_ctx.get("face_shape"),
                    body_proportion=raw_ctx.get("body_proportion"),
                    preferred_styles=raw_ctx.get("preferred_styles") or [],
                    favorite_colors=raw_ctx.get("favorite_colors") or [],
                    clothing_sizes=raw_ctx.get("clothing_sizes") or {},
                    fit_preferences=raw_ctx.get("fit_preferences") or [],
                    budget_tier=raw_ctx.get("budget_tier", "mid"),
                    wardrobe_categories=raw_ctx.get("wardrobe_categories") or [],
                )
            elif auth_header:
                # 2. Or validate token and query user profile from Supabase directly
                verified_user = validate_supabase_token(auth_header)
                if verified_user:
                    user_context = fetch_user_profile_context_from_supabase(verified_user["id"], auth_header)

            try:
                res = search_and_rank_products(filter_params, user_context)
                status = HTTPStatus.OK if res.get("ok") else HTTPStatus.SERVICE_UNAVAILABLE
                self._send_json(res, status=status)
            except Exception as e:
                self._send_json({"ok": False, "error": f"Shopping search failed: {e}"}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        if path == "/api/analyze":
            face_data_url = body.get("face_image")
            body_data_url = body.get("body_image")

            face_bgr = _data_url_to_bgr(face_data_url)
            body_bgr = _data_url_to_bgr(body_data_url)

            if face_bgr is None and body_bgr is None:
                self._send_json(
                    {"ok": False, "error": "Provide at least a face image or a body image."},
                    status=HTTPStatus.BAD_REQUEST,
                )
                return

            output_dir = BACKEND_ROOT / "output" / "personal"
            output_dir.mkdir(parents=True, exist_ok=True)

            try:
                profile = analyze_person(
                    face_image=face_bgr,
                    body_image=body_bgr,
                    output_dir=output_dir,
                    save_name="ui_personal_analysis",
                )

                formatted_text = format_person_profile(profile)

                # Prepare annotated image data URLs for instant display
                face_ann_url = None
                body_ann_url = None
                if profile.get("face_analysis") and profile["face_analysis"].get("annotated_image_path"):
                    face_ann_url = _file_to_data_url(profile["face_analysis"]["annotated_image_path"])
                if profile.get("body_analysis") and profile["body_analysis"].get("annotated_image_path"):
                    body_ann_url = _file_to_data_url(profile["body_analysis"]["annotated_image_path"])

                self._send_json({
                    "ok": True,
                    "profile": profile,
                    "formatted_text": formatted_text,
                    "face_annotated_url": face_ann_url,
                    "body_annotated_url": body_ann_url,
                })
            except Exception as e:
                self._send_json(
                    {"ok": False, "error": f"Analysis failed: {str(e)}"},
                    status=HTTPStatus.INTERNAL_SERVER_ERROR,
                )
            return

        if path.startswith("/api/"):
            self._send_json({"ok": False, "error": f"API endpoint not found: {path}"}, status=HTTPStatus.NOT_FOUND)
            return

        self.send_error(HTTPStatus.NOT_FOUND, "Endpoint not found")

    def _send_json(self, payload: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self._send_cors_headers()
        self.end_headers()
        self.wfile.write(raw)


def run_ui(
    host: str = "127.0.0.1",
    port: int | None = None,
    open_browser: bool = True,
) -> None:
    """Start the minimal Personal Analysis testing UI server."""
    actual_port = port or find_free_port(5000, 5050)
    server_address = (host, actual_port)
    httpd = ThreadingHTTPServer(server_address, PersonalAnalysisHandler)

    url = f"http://{host}:{actual_port}/"
    print("=" * 60)
    print("  AI Fashion Stylist — Personal Analysis Test UI")
    print("=" * 60)
    print(f"  Server running at: {url}")
    print("  Press Ctrl+C to stop.")
    print("=" * 60)

    if open_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping UI server.")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    run_ui()
