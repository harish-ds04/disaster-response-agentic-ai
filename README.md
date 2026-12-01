# Agentic AI-Powered Disaster Assessment & Emergency Response System

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A security-hardened, runnable prototype combining UAV aerial video, camera/GNSS metadata, road network & critical facility GIS data, and a 5-agent Gemini-backed reasoning pipeline to assess disaster damage, evaluate georeferencing accuracy against a **10 m** target, and output explainable emergency dispatch plans.

---

## How This Meets the Problem Statement

1. **Multi-Object & Hazard Detection (`detection.py`)**: Streams UAV video with frame-stride skipping and batched inference via an injectable `ObjectDetector` interface (`YOLODetector` for Ultralytics YOLO when available + `LightweightContourDetector` edge fallback) to detect `person`, `vehicle`, `building`, `damaged_building`, `blocked_road`, and `flooded_area`.
2. **Pinhole Georeferencing (`georeference.py`)**: Projects pixel detections to WGS84 `(lat, lon)` and local ENU `(east_m, north_m)` using camera intrinsics (`fx, fy, cx, cy, k1, k2, p1, p2, k3`), Brown-Conrady undistortion, UAV GNSS `(lat, lon, alt_m)` + `(yaw, pitch, roll)` rotation matrices, ray-to-ground intersection, and `pyproj` Azimuthal Equidistant transformations.
3. **Hazard-Aware Spatial Reasoning (`geospatial.py`)**: Builds an in-memory road graph, dynamically downgrades/blocks segments near detected `blocked_road` or `flooded_area` hazards, computes nearest critical facilities (`hospital`, `shelter`, `depot`), and finds cached Dijkstra shortest accessible routes.
4. **Five Cooperating AI Agents (`agents.py`)**: `ImageInterpreterAgent` -> `DamageAnalystAgent` -> `SpatialReasonerAgent` -> `PrioritiserAgent` -> `ResponsePlannerAgent`, coordinated by `AgentOrchestrator` with typed Pydantic v2 schemas and Gemini (`google-genai`) + deterministic rule-based fallback.
5. **Explainable Dispatch Recommendations (`planning.py`, `agents.py`)**: Matches available SAR teams, trauma medical units, engineering crews, and supply convoys to prioritized sectors via accessible routes, attaching a human-readable **"Why"** to every recommendation.
6. **Multi-Format Visual & Geospatial Exports (`export.py`, `visualisation.py`, `static/`)**: Produces an annotated MP4 video, interactive color-blind-safe Leaflet map (showing detections, damaged zones, road conditions, facilities, routes, and deployments together), RFC 7946 `detections.geojson`, and formula-safe `detections.csv`.
7. **10 m Georeferencing Accuracy Evaluation (`evaluation.py`)**: Evaluates mean, median, max, and RMSE positional error in meters against synthetic ground truth (`target <= 10.0 m`).

---

## Architecture

```mermaid
flowchart LR
    U["UAV Video + Telemetry/GIS JSON\n(Streamed & Validated)"] --> I["ingestion.py\n(Stride Sampling)"]
    I --> D["detection.py\n(YOLO / Lightweight Fallback)"]
    D --> G["georeference.py\n(Undistort + Ray-Ground + pyproj)"]
    G --> S["geospatial.py\n(Hazard-Aware Road Graph & Dijkstra)"]
    G --> E["evaluation.py\n(10 m Synthetic GT Check)"]
    G --> A1["ImageInterpreterAgent"]
    S --> A3["SpatialReasonerAgent"]
    A1 --> A2["DamageAnalystAgent"]
    A2 --> A3
    A3 --> A4["PrioritiserAgent"]
    A4 --> A5["ResponsePlannerAgent\n(Gemini / Deterministic Fallback)"]
    A5 --> EX["export.py & visualisation.py\n(GeoJSON, CSV, MP4, JSON)"]
    EX --> UI["FastAPI + Accessible Leaflet UI"]
```

---

## Project Structure

```text
disaster-response-agentic-ai/
├── .env.example
├── Dockerfile
├── LICENSE
├── README.md
├── SECURITY.md
├── pyproject.toml
├── requirements.txt
├── requirements-dev.txt
├── sample_outputs/
│   ├── annotated_output.mp4
│   ├── detections.csv
│   ├── detections.geojson
│   ├── georeferencing_eval.json
│   ├── map_view_snapshot.json
│   └── recommendations.json
├── scripts/
│   ├── check_accessibility.py
│   └── run_demo.py
├── src/disaster_response/
│   ├── agents.py
│   ├── api.py
│   ├── config.py
│   ├── detection.py
│   ├── evaluation.py
│   ├── exceptions.py
│   ├── export.py
│   ├── georeference.py
│   ├── geospatial.py
│   ├── ingestion.py
│   ├── logging_config.py
│   ├── pipeline.py
│   ├── planning.py
│   ├── schemas.py
│   ├── security.py
│   ├── synthetic_data.py
│   ├── visualisation.py
│   └── static/
│       ├── app.js
│       ├── index.html
│       └── styles.css
└── tests/
```

---

## Setup & Running Locally

### 1. Create Virtual Environment & Install Dependencies

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements-dev.txt
pip install --no-deps -e .
```

*(Optional)* To enable Ultralytics YOLO inference instead of the lightweight edge contour detector:
```bash
pip install ultralytics
```

### 2. Configure Environment Variables

Copy `.env.example` to `.env` (never commit `.env`):

```bash
cp .env.example .env
```

- Leave `GEMINI_API_KEY` empty to run in **deterministic rule-based fallback mode** with zero external API calls.
- Set `GEMINI_API_KEY` to enable Gemini (`google-genai`) narrative reasoning and dispatch explanations.

### 3. Run the End-to-End Synthetic Demo CLI

```bash
python scripts/run_demo.py
```

This generates a synthetic UAV mission, runs the full pipeline, and exports `sample_outputs/`.

### 4. Start the Web Application & Interactive Map

```bash
uvicorn disaster_response.api:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` in your browser and click **"Run Synthetic Mission Pipeline"**, or upload your own UAV video and mission metadata JSON.

---

## Google Services Usage

- **Google Gen AI SDK (`google-genai`) / Gemini (`gemini-2.5-flash`)**: Used inside `GeminiLLMClient` (`src/disaster_response/agents.py`) to synthesize concise situational observations, damage narratives, spatial summaries, triage rationale, and refined `"why"` explanations for dispatch recommendations under strict Pydantic JSON schema enforcement and `<untrusted_data>` prompt-injection delimiters. When no API key is configured, the system falls back deterministically so everything remains runnable offline.
- **Docker / Cloud Run Compatibility**: Included a minimal non-root [`Dockerfile`](Dockerfile) listening on `$PORT` (default `8080`) for optional Cloud Run deployment:
  ```bash
  gcloud run deploy disaster-response-ai --source . --region us-central1 --allow-unauthenticated
  ```
  (Set `GEMINI_API_KEY` via Cloud Run Secret Manager rather than plaintext env vars in production.)

---

## Testing, Quality, Security & Accessibility Verification

```bash
# Unit, security, integration, and API tests with coverage
pytest --cov=disaster_response --cov-report=term-missing

# Linting & security lint rules
ruff check src tests scripts

# Formatting & strict static type checking
black --check src tests scripts
mypy src

# Security SAST & dependency vulnerability checks
bandit -r src -c pyproject.toml
pip-audit -r requirements.txt

# Automated HTML/ARIA/contrast accessibility check
python scripts/check_accessibility.py
```

### Observed Verification Results

- **`pytest --cov=disaster_response --cov-report=term-missing`**: **43 passed** in 9.97s (**91% total coverage**, 1,498 statements)
- **`ruff check src tests scripts`**: **All checks passed** (0 issues)
- **`black --check src tests scripts`**: **28 files unchanged**
- **`mypy src`**: **Success: no issues found in 18 source files** (`strict = true`)
- **`bandit -r src -c pyproject.toml`**: **0 issues identified** across 2,898 lines of code
- **`pip-audit --local --skip-editable`**: **No known vulnerabilities found**
- **`python scripts/check_accessibility.py`**: **PASS** (semantic landmarks, `lang`, skip-link, `aria-live`, single `<h1>`, explicit form labels, `:focus-visible`, non-color-only legend)
- **Synthetic Georeferencing Evaluation (`sample_outputs/georeferencing_eval.json`)**: `43/43` matched synthetic ground-truth targets, **mean error `1.629 m`**, **median `1.347 m`**, **max `4.025 m`**, **RMSE `1.853 m`** -> **PASS** against the `<= 10.0 m` target.

---

## Requirements-to-Implementation Traceability

| Requirement | Module / File | Verification |
|---|---|---|
| Detect people, vehicles, buildings, hazards | `src/disaster_response/detection.py` | `tests/test_export_and_visualisation.py`, `tests/test_pipeline_integration.py` |
| Pinhole georeferencing (`<= 10 m` target) | `src/disaster_response/georeference.py` | `tests/test_georeference.py` (nadir & tilted known-answer + distortion) |
| Spatial reasoning (roads, facilities, routes) | `src/disaster_response/geospatial.py` | `tests/test_geospatial_and_planning.py` |
| 5 cooperating AI agents + Gemini fallback | `src/disaster_response/agents.py` | `tests/test_agents_and_prompt_injection.py` |
| Explainable resource & route recommendations | `src/disaster_response/planning.py` | `tests/test_geospatial_and_planning.py`, `sample_outputs/recommendations.json` |
| Annotated video, Leaflet map, GeoJSON, CSV | `src/disaster_response/export.py`, `visualisation.py`, `static/` | `tests/test_export_and_visualisation.py`, `tests/test_api.py` |
| Synthetic data generator & 10 m evaluation | `src/disaster_response/synthetic_data.py`, `evaluation.py` | `tests/test_evaluation.py`, `sample_outputs/georeferencing_eval.json` |
| Edge-friendly streaming & batching | `src/disaster_response/ingestion.py`, `pipeline.py` | `tests/test_pipeline_integration.py` |
| Security (uploads, XSS, CSV, prompt injection) | `src/disaster_response/security.py`, `api.py`, `SECURITY.md` | `tests/test_security_and_validation.py`, `tests/test_api.py`, `bandit` |
| Accessibility (WCAG-AA, keyboard, non-color symbols) | `src/disaster_response/static/*`, `scripts/check_accessibility.py` | `tests/test_api.py::test_frontend_accessibility_audit` |

---

## Honest Limitations & Future Work

- **Synthetic Ground Truth Only**: No real labelled disaster UAV dataset is bundled. The `<= 10 m` georeferencing evaluation is measured on **synthetic ground-truth targets** generated alongside calibrated pinhole/GNSS noise.
- **No Trained Disaster-Specific Classifier**: `LightweightContourDetector` is a deterministic colour/contour heuristic for synthetic imagery and offline fallback; `YOLODetector` wraps general pretrained weights (`yolov8n.pt`) and does not claim disaster-specific structural damage accuracy.
- **Modeling Assumptions**: Assumes locally flat terrain (`elevation = 0 m` datum), calibrated pinhole intrinsics, and synchronized frame telemetry. Steep terrain requires integrating a Digital Elevation Model (DEM) ray-marcher.
- **Out of Scope (Future Work)**: Synthetic Aperture Radar (SAR) all-weather imaging, hyperspectral flood/chemical mapping, multi-UAV swarm coordination, and DEM terrain correction.
