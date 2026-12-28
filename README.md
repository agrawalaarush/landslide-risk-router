# Landslide Risk Router

Landslide risk for the **Rishikesh → Kedarnath road (NH-7 / NH-107)**, segment by segment, for the next 7 days, on a 3D map of the Garhwal Himalaya.

> **Live demo:** _link added after deploy_. ⚠️ Risk estimates from a statistical model, not a safety guarantee. Always follow official advisories.

## Why
Every monsoon, landslides cut the Char Dham roads. Maps show a closure only after it happens. This app answers the question a driver actually has: *is it safe to drive this road this week, and where is the danger?*

## What it does
| Feature | How |
|---|---|
| 7-day risk outlook | Rain forecast (Open-Meteo) + the last 30 days of rain → risk level per 500 m of road |
| Where the danger is | Risky stretches listed as km-from-start "milestones"; click to fly there |
| Why it's risky | Per-segment drivers: which rain window and which terrain factors push the risk up |
| Best day to travel | Day with the lowest worst-stretch risk in the forecast |
| Historical replays | June 2013 Kedarnath disaster, wettest spell since 2015 |

## How it works
```
Terrain (Copernicus DEM) ──┐
Rivers, roads (OSM) ───────┼─► 1 km cells across Garhwal ─► Model 1: susceptibility ─┐
GSI + NASA landslide maps ─┘                                 (where slides happen)   ├─► risk per road segment per day
Rain history (ERA5) + dated landslides ───────────────────► Model 2: rain trigger ──┘        │
                                                             (when they happen)               ▼
                     React + CesiumJS (3D map) ◄──── FastAPI ◄── live forecast / replays
```
Two-stage design (terrain susceptibility × rainfall trigger), the same idea as NASA's LHASA. Details and design choices: [ml/README.md](ml/README.md).

## Results
Validated honestly: terrain model with **20 km spatial-block CV**, rain model on **later years it never saw**, each against a simple baseline.

| Model | Score | Baseline |
|---|---|---|
| Terrain susceptibility | _ROC AUC after real run_ | slope alone |
| Rain trigger | _ROC AUC after real run_ | 3-day rain alone |

Full numbers: `ml/outputs/*.json` (and in the app under "How this works").

## Repo
| Folder | What |
|---|---|
| `config/` | Corridor + region definition, model settings |
| `pipeline/` | Week 1 corridor data (`run_week1.py`), Week 2 regional data + training (`run_week2.py`) |
| `ml/` | The two models and artifact export |
| `backend/` | FastAPI service ([endpoints](backend/README.md)); `artifacts/` = trained models + road data |
| `frontend/` | React + TypeScript + CesiumJS app |
| `tests/` | Synthetic-world end-to-end tests (no network) |

## Run it
```bash
# 1. data + models (first run ~1 h, mostly downloads; everything is cached)
python -m venv .venv && .venv\Scripts\activate     # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cd pipeline
python run_week1.py          # corridor: roads, terrain, rain
python run_week2.py          # region: terrain, labels, rain, both models, API artifacts
# put GSI Bhukosh landslide inventory downloads (zip/shp/kml) in data/raw/gsi/ first

# 2. API
cd ../backend && pip install -r requirements.txt && uvicorn app.main:app --reload

# 3. app
cd ../frontend && npm install && npm run dev       # http://localhost:5173
```
Tests: `pytest -q tests` (builds a synthetic Garhwal and checks the models rediscover the planted rules).

## Deploy (free)
| Part | Where | Steps |
|---|---|---|
| API | Render | New → Blueprint → this repo (uses `render.yaml`) |
| App | Vercel | New project → root `frontend/` → env `VITE_API_URL=<Render URL>` (optional `VITE_CESIUM_ION_TOKEN`) |

## Data
| Data | Source | Licence |
|---|---|---|
| Roads, rivers | OpenStreetMap | ODbL |
| Elevation | Copernicus DEM GLO-30/GLO-90 | Copernicus licence |
| Landslide inventory | Geological Survey of India, Bhukosh | GSI terms |
| Dated landslides | NASA Global Landslide Catalog | NASA open data |
| Rain history / forecast | ERA5 and forecast models via Open-Meteo | CC BY 4.0 |
| Map imagery / terrain | Esri World Imagery and Elevation (or Cesium ion) | provider terms |

## Limitations
- Landslide catalogues are incomplete and news-biased; dated events are few, so the rain model is the weaker half.
- Rain data is coarse (~10–25 km) for mountain valleys; trained on ERA5, served on forecasts.
- Risk is relative to ordinary monsoon days, not a calibrated probability.
- Covers one corridor. The method transfers to any Himalayan road by changing `config/corridor.yaml`.

Built by Aarush Agrawal (B.Tech CSE, Full Stack AI, UPES).
