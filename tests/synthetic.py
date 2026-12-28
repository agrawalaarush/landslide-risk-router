"""Build a fake Garhwal where the rules are known, so the whole pipeline can be tested offline.

Planted rules: landslides favour steep, concave cells near rivers, and happen after heavy
multi-day rain. If the models are wired correctly they rediscover this (AUC well above 0.5,
slope + rain as top factors).

    LRR_DATA=/tmp/synth/data python tests/synthetic.py
"""
from __future__ import annotations

import os
import sys
import zipfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.ndimage import gaussian_filter
from shapely.geometry import LineString, box

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "pipeline"), str(ROOT / "backend")]
from app.features import add_rain_windows  # noqa: E402
from common import INTERIM, RAW, load_config  # noqa: E402
from grid import CellGrid, cell_id  # noqa: E402
from r03_region_rain import nearest_point, region_points  # noqa: E402
from s01_roads import segment_lines  # noqa: E402
from s04_rainfall import grid_points  # noqa: E402

rng = np.random.default_rng(7)


def smooth(shape, sigma, lo, hi):
    a = gaussian_filter(rng.normal(size=shape), sigma)
    a = (a - a.min()) / (a.max() - a.min())
    return lo + a * (hi - lo)


def build() -> None:
    cfg = load_config()
    crs, bbox = cfg["metric_crs"], cfg["region"]["bbox"]
    to_m = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    x0, y1 = to_m.transform(bbox[0], bbox[3])
    x1, y0 = to_m.transform(bbox[2], bbox[1])
    size = cfg["region"]["cell_m"]
    grid = CellGrid(left=x0, top=y1, size=size, n_rows=int((y1 - y0) // size), n_cols=int((x1 - x0) // size), crs=crs)
    grid.save(INTERIM / "cell_grid.json")
    shp = (grid.n_rows, grid.n_cols)

    f = {
        "elev_mean": smooth(shp, 8, 400, 5000), "relief": smooth(shp, 3, 50, 900),
        "slope_mean": smooth(shp, 3, 5, 40), "curv_mean": smooth(shp, 2, -2, 2),
        "concave_frac": smooth(shp, 2, 0, 0.7), "aspect_sin": smooth(shp, 2, -1, 1),
        "aspect_cos": smooth(shp, 2, -1, 1), "dist_river_m": smooth(shp, 4, 0, 6000),
        "dist_road_m": smooth(shp, 4, 0, 8000),
    }
    f["slope_p90"] = f["slope_mean"] + smooth(shp, 2, 3, 15)
    f["steep_frac_30"] = np.clip((f["slope_p90"] - 25) / 30, 0, 1)
    rows, cols = np.indices(shp)
    cells = pd.DataFrame({"row": rows.ravel(), "col": cols.ravel(), "valid_frac": 1.0})
    for k, v in f.items():
        cells[k] = v.ravel().astype("float32")
    cells.insert(0, "cell_id", cell_id(cells.row, cells.col))
    cells["x"], cells["y"] = grid.rc_to_xy(cells.row, cells.col)
    lon, lat = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(cells.x.values, cells.y.values)
    cells["lon"], cells["lat"] = lon, lat
    cells.to_parquet(INTERIM / "cells.parquet", index=False)

    # planted terrain rule
    z = (0.18 * (cells.slope_p90 - 30) + 3 * cells.concave_frac - cells.dist_river_m / 2500 + 0.004 * cells.relief)
    p_true = 1 / (1 + np.exp(-(z - 2.5)))
    slid = rng.random(len(cells)) < p_true * 0.5
    print(f"synthetic: {len(cells):,} cells, {slid.sum():,} landslide cells")

    # GSI download: a zip holding a shapefile of small polygons (some dated)
    sl = cells[slid]
    polys = [box(x - 150, y - 150, x + 150, y + 150) for x, y in zip(sl.x, sl.y)]
    gsi = gpd.GeoDataFrame({"Date_Occ": [None] * len(polys)}, geometry=polys, crs=crs).to_crs("EPSG:4326")
    gsi_dir = RAW / "gsi" / "work"
    gsi_dir.mkdir(parents=True, exist_ok=True)
    gsi.to_file(gsi_dir / "Uttarakhand_LS_Inventory.shp")
    with zipfile.ZipFile(RAW / "gsi" / "bhukosh_download.zip", "w") as z:
        for p in gsi_dir.iterdir():
            z.write(p, p.name)
    for p in gsi_dir.iterdir():
        p.unlink()
    gsi_dir.rmdir()

    # region rain: shared daily monsoon driver + local noise
    pts = region_points(bbox, cfg["region_rain"]["grid_step_deg"])
    pts = pts[pts.point_id.isin(set(nearest_point(pts, cells.lat, cells.lon)))].reset_index(drop=True)
    pts.to_parquet(INTERIM / "region_rain_points.parquet", index=False)
    dates = pd.date_range(cfg["region_rain"]["start_date"], cfg["region_rain"]["end_date"])
    doy = dates.dayofyear.values
    season = np.exp(-((doy - 205) / 35.0) ** 2)
    driver = rng.gamma(0.6, 12, len(dates)) * season * (1 + 2.5 * (rng.random(len(dates)) < 0.03))
    rain = pd.concat([pd.DataFrame({"point_id": pid, "date": dates,
                                    "rain_mm": np.clip(driver * rng.lognormal(0, 0.4, len(dates)), 0, 400)})
                      for pid in pts.point_id], ignore_index=True)
    rain = add_rain_windows(rain)
    rain.to_parquet(INTERIM / "region_rain.parquet", index=False)

    # dated events: susceptible cells on very wet days
    wet = rain[(rain.rain_3d > rain.rain_3d.quantile(0.995))]
    cand = cells[slid].copy()
    cand["point_id"] = nearest_point(pts, cand.lat, cand.lon)
    ev = cand.merge(wet[["point_id", "date"]], on="point_id").sample(160, random_state=1)
    acc = rng.choice(["1km", "5km", "10km", "25km"], len(ev), p=[0.35, 0.35, 0.2, 0.1])
    jitter = rng.normal(0, 0.003, (len(ev), 2))
    glc = pd.DataFrame({"event_date": ev.date.dt.strftime("%m/%d/%Y %I:%M:%S %p").values,
                        "latitude": ev.lat.values + jitter[:, 0], "longitude": ev.lon.values + jitter[:, 1],
                        "landslide_trigger": "downpour", "landslide_size": "medium", "location_accuracy": acc})
    glc.to_csv(RAW / "glc_export.csv", index=False)
    print(f"synthetic: {len(glc)} dated NASA-style events, {len(pts)} rain points")

    # corridor (Week 1 outputs): road along the waypoints, its rain history
    wp = cfg["waypoints"]
    line = gpd.GeoSeries([LineString([(w["lon"], w["lat"]) for w in wp])], crs="EPSG:4326").to_crs(crs)
    lines = gpd.GeoDataFrame({"name": ["NH-7"], "highway": ["trunk"]}, geometry=line.values, crs=crs)
    segs = segment_lines(lines, cfg["roads"]["segment_length_m"])
    segs["on_main_route"] = True
    segs.to_file(INTERIM / "segments.gpkg", layer="segments")
    cpts = grid_points(segs, cfg["rainfall"]["grid_step_deg"])
    pd.DataFrame(cpts.drop(columns="geometry")).to_parquet(INTERIM / "rain_points.parquet", index=False)
    cr = pd.concat([pd.DataFrame({"point_id": pid, "date": dates,
                                  "rain_mm": np.clip(driver * rng.lognormal(0, 0.4, len(dates)), 0, 400)})
                    for pid in cpts.point_id], ignore_index=True)
    cr.loc[cr.date.isin(pd.to_datetime(["2013-06-16", "2013-06-17"])), "rain_mm"] = 160.0  # plant the 2013 storm
    cr.to_parquet(INTERIM / "rain_daily.parquet", index=False)
    print(f"synthetic: {len(segs)} corridor segments, {len(cpts)} corridor rain points")


if __name__ == "__main__":
    assert os.environ.get("LRR_DATA"), "set LRR_DATA to a scratch folder, never your real data/"
    build()
