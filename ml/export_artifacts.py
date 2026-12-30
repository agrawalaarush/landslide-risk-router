"""Package what the API needs into backend/artifacts/ (small files, committed to git).

  segments.geojson   road segments + terrain susceptibility + top terrain factors + rain point
  susc_cells.json    susceptibility of the ~1 km cells around the road (map heat layer)
  corridor.json      waypoints + bounds
  scenarios/*.json   historical rain replays (e.g. the June 2013 Kedarnath disaster)
"""
from __future__ import annotations

import json

import geopandas as gpd
import numpy as np
import pandas as pd
import xgboost as xgb

from _paths import ARTIFACTS, INTERIM, load_config
from grid import CellGrid, cell_id
from r01_region_terrain import STATIC_FEATURES

FEATURE_LABELS = {
    "elev_mean": "elevation", "relief": "height difference within 1 km", "slope_mean": "average slope",
    "slope_p90": "steepest slopes", "steep_frac_30": "share of ground steeper than 30°",
    "curv_mean": "slope shape", "concave_frac": "hollows that collect water",
    "aspect_sin": "slope direction (E–W)", "aspect_cos": "slope direction (N–S)",
    "dist_river_m": "distance to stream or river", "dist_road_m": "distance to road cuts",
}


def snap_key(lat, lon, step: float) -> list[str]:
    la = np.round(np.round(np.asarray(lat) / step) * step, 4)
    lo = np.round(np.round(np.asarray(lon) / step) * step, 4)
    return [f"{a:.2f},{b:.2f}" for a, b in zip(la, lo)]


def segment_cells(segs: gpd.GeoDataFrame, grid: CellGrid) -> list[list[str]]:
    out = []
    for geom in segs.geometry:
        d = np.arange(0, geom.length + 1, 100.0)
        pts = [geom.interpolate(v) for v in d]
        r, c, ok = grid.xy_to_rc([p.x for p in pts], [p.y for p in pts])
        out.append(sorted(set(cell_id(r[ok], c[ok]).tolist())))
    return out


def top_factors(model: xgb.XGBClassifier, X: pd.DataFrame, n: int = 3) -> list[list[dict]]:
    contrib = model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)[:, :-1]
    out = []
    for row, vals in zip(contrib, X.itertuples(index=False)):
        order = np.argsort(-row)[:n]
        out.append([{"feature": X.columns[i], "label": FEATURE_LABELS.get(X.columns[i], X.columns[i]),
                     "value": round(float(vals[i]), 2), "effect": round(float(row[i]), 3)}
                    for i in order if row[i] > 0])
    return out


def scenario(rain: pd.DataFrame, pts: pd.DataFrame, step: float, sid: str, title: str,
             blurb: str, first: str, last: str) -> dict:
    lead = pd.Timestamp(first) - pd.Timedelta(days=35)
    r = rain[(rain.date >= lead) & (rain.date <= pd.Timestamp(last))].merge(pts, on="point_id")
    r["key"] = snap_key(r.lat, r.lon, step)
    series = {k: {"dates": g.date.dt.strftime("%Y-%m-%d").tolist(), "rain_mm": g.rain_mm.round(1).tolist()}
              for k, g in r.sort_values("date").groupby("key")}
    return {"id": sid, "title": title, "blurb": blurb,
            "days": pd.date_range(first, last).strftime("%Y-%m-%d").tolist(), "series": series}


def main() -> None:
    cfg = load_config()
    crs, step = cfg["metric_crs"], cfg["rainfall"]["grid_step_deg"]
    grid = CellGrid.load(INTERIM / "cell_grid.json")
    cells = pd.read_parquet(INTERIM / "cells.parquet").merge(
        pd.read_parquet(INTERIM / "cells_susc.parquet", columns=["cell_id", "susc"]))
    model = xgb.XGBClassifier()
    model.load_model(ARTIFACTS / "susceptibility_model.json")

    segs = gpd.read_file(INTERIM / "segments.gpkg", layer="segments").to_crs(crs)
    segs["cells"] = segment_cells(segs, grid)
    by_id = cells.set_index("cell_id")
    worst = []
    for cs in segs.cells:
        cs = [c for c in cs if c in by_id.index]
        worst.append(max(cs, key=lambda c: by_id.at[c, "susc"]) if cs else None)
    segs["cell_id"] = worst
    missing = segs.cell_id.isna().sum()
    if missing:
        print(f"  {missing} segments outside the grid; using nearest cell")
        from scipy.spatial import cKDTree
        tree = cKDTree(cells[["x", "y"]].values)
        cen = segs.geometry[segs.cell_id.isna()].centroid
        segs.loc[segs.cell_id.isna(), "cell_id"] = cells.cell_id.values[tree.query(np.c_[cen.x, cen.y])[1]]
    seg_cells = by_id.loc[segs.cell_id]
    segs["susceptibility"] = seg_cells.susc.values
    segs["terrain_factors"] = top_factors(model, seg_cells[STATIC_FEATURES].reset_index(drop=True))

    out = segs.to_crs("EPSG:4326")
    cen = segs.geometry.centroid.to_crs("EPSG:4326")
    out["rain_key"] = snap_key(cen.y, cen.x, step)
    out["length_m"] = segs.length.round(0)
    keep = ["segment_id", "road_name", "highway", "on_main_route", "length_m", "susceptibility",
            "terrain_factors", "rain_key", "cell_id", "geometry"]
    out = out[keep]
    out["geometry"] = out.geometry.simplify(0.00002)
    fc = json.loads(out.to_json(drop_id=True))
    for f in fc["features"]:     # 5 decimals ~ 1 m: plenty, and keeps the file small
        f["geometry"]["coordinates"] = [[round(x, 5), round(y, 5)] for x, y in f["geometry"]["coordinates"]]
        f["properties"]["susceptibility"] = round(f["properties"]["susceptibility"], 4)
    (ARTIFACTS / "segments.geojson").write_text(json.dumps(fc, separators=(",", ":")))
    print(f"segments.geojson: {len(out)} segments, susceptibility "
          f"{out.susceptibility.min():.2f}–{out.susceptibility.max():.2f}")

    # heat layer: cells within 5 km of the road
    near = cells[["x", "y"]].values
    route = segs.geometry.union_all().buffer(5000)
    inside = gpd.GeoSeries(gpd.points_from_xy(near[:, 0], near[:, 1]), crs=crs).within(route).values
    heat = cells.loc[inside, ["lon", "lat", "susc"]].round({"lon": 4, "lat": 4, "susc": 3})
    (ARTIFACTS / "susc_cells.json").write_text(json.dumps(
        {"cell_m": grid.size, "cells": heat.values.tolist()}, separators=(",", ":")))
    print(f"susc_cells.json: {len(heat)} cells")

    (ARTIFACTS / "corridor.json").write_text(json.dumps({
        "name": cfg["name"], "description": cfg["description"], "waypoints": cfg["waypoints"],
        "bounds": [round(v, 4) for v in out.total_bounds.tolist()], "rain_grid_deg": step}, indent=2))

    # replays from the corridor's real rain history
    rain = pd.read_parquet(INTERIM / "rain_daily.parquet", columns=["point_id", "date", "rain_mm"])
    pts = pd.read_parquet(INTERIM / "rain_points.parquet")
    (ARTIFACTS / "scenarios").mkdir(exist_ok=True)
    scen = [scenario(rain, pts, step, "kedarnath_2013", "June 2013: Kedarnath disaster",
                     "Extreme rain on 16–17 June 2013 triggered floods and hundreds of landslides along this road.",
                     "2013-06-10", "2013-06-22")]
    wet = rain[rain.date.dt.year >= 2015].groupby("date").rain_mm.mean().rolling(3).sum().idxmax()
    scen.append(scenario(rain, pts, step, f"wettest_{wet:%Y%m}", f"{wet:%B %Y}: wettest spell since 2015",
                         "The 3 wettest consecutive days on this road since 2015 (rain averaged along the route).",
                         f"{wet - pd.Timedelta(days=7):%Y-%m-%d}", f"{wet + pd.Timedelta(days=4):%Y-%m-%d}"))
    for s in scen:
        (ARTIFACTS / "scenarios" / f"{s['id']}.json").write_text(json.dumps(s, separators=(",", ":")))
        print(f"scenario {s['id']}: {len(s['days'])} days, {len(s['series'])} rain points")


if __name__ == "__main__":
    main()
