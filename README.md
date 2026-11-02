# Landslide Risk Router

Per-road-segment landslide risk forecasting + safer route suggestions for Uttarakhand hill roads, on a 3D Cesium map.

> **Status:** Week 1 done (data pipeline). Next: regional training grid. MVP corridor: **Rishikesh → Kedarnath (Gaurikund road head)**.

## Why
Monsoon landslides block Uttarakhand roads every year. Existing maps show closures *after* they happen. This project estimates *where and when* risk is high, so travellers and operators can plan ahead.

⚠️ Risk estimates only, not a guarantee of safety. Always follow official advisories.

## How it works
```
Rain forecast ─┐
DEM terrain ───┼─► features per 500 m road segment ─► XGBoost ─► risk score ─► PostGIS
Landslide hist ┘                                                        │
                           React + Cesium ◄── FastAPI (route, risk, explain) ◄┘
```

## Repo layout
| Folder | What |
|---|---|
| `config/` | Corridor definition (bbox, waypoints, segment length, data windows) |
| `pipeline/` | Data download + feature building scripts (`s01` → `s05`) |
| `ml/` | Training set, models, evaluation (week 2–3) |
| `backend/` | FastAPI service (week 4) |
| `frontend/` | React + CesiumJS app (week 5) |
| `notebooks/` | Exploration |
| `data/` | Generated; git-ignored |

## Week 1 pipeline
| Step | Script | Output |
|---|---|---|
| 1 | `s01_roads.py` | OSM roads in corridor → ~500 m segments (`segments.gpkg`) |
| 2 | `s02_terrain.py` | Copernicus DEM → slope, aspect, curvature, relief, distance to river per segment |
| 3 | `s03_landslides.py` | NASA GLC + COOLR events → matched to segments |
| 4 | `s04_rainfall.py` | ERA5 daily rain (Open-Meteo) + 3/7/15/30-day totals + antecedent index |
| 5 | `s05_sanity_map.py` | `week1_map.html` to eyeball everything |

### Run it
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cd pipeline
python run_week1.py          # or: python run_week1.py 3 4
```
Geo libs on Windows: if `pip install` fails for rasterio/geopandas, use conda:
`conda create -n lrr -c conda-forge python=3.12 geopandas rasterio osmnx` then `pip install -r requirements.txt`.

## Data sources
| Data | Source | Licence |
|---|---|---|
| Road network, rivers | OpenStreetMap (Overpass via OSMnx) | ODbL |
| Elevation | Copernicus DEM GLO-30 / GLO-90 (AWS open data) | Copernicus licence |
| Landslide events | NASA Global Landslide Catalog, NASA COOLR | NASA open data |
| Rainfall | ERA5 reanalysis via Open-Meteo archive API | CC BY 4.0 |

## Roadmap
- [x] **W1** Data pipeline for one corridor
- [ ] **W2** Training set (segment × day), baseline model, spatial/temporal CV
- [ ] **W3** Rain features, tuning, SHAP explanations
- [ ] **W4** FastAPI: risk + risk-aware routing endpoints
- [ ] **W5** React + Cesium frontend
- [ ] **W6** Forecast refresh job, deploy, write-up + demo

## Known limitations
- Landslide catalogs are incomplete (mostly news-reported events) → labels are noisy, negatives aren't truly "no landslide"
- ERA5 rainfall is coarse (~10–25 km) for mountain terrain
- Copernicus DEM is a surface model (includes trees/buildings)
