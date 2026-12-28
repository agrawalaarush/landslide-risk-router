"""Week 2 / step 3 — Daily rain on a 0.25° grid across the region (ERA5 via Open-Meteo).

Only grid points within reach of a dated landslide or a land cell are fetched. Every point is
cached on disk (data/raw/rain/), so a run stopped by the free-tier quota resumes where it left off.
Output: data/interim/region_rain_points.parquet, data/interim/region_rain.parquet
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from common import INTERIM, load_config
from s04_rainfall import RAIN_DIR, LongRateLimit, fetch_point

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app.features import add_rain_windows  # noqa: E402


def region_points(bbox, step: float) -> pd.DataFrame:
    lats = np.arange(np.ceil(bbox[1] / step) * step, bbox[3] + 1e-9, step)
    lons = np.arange(np.ceil(bbox[0] / step) * step, bbox[2] + 1e-9, step)
    la, lo = np.meshgrid(lats, lons, indexing="ij")
    pts = pd.DataFrame({"lat": la.ravel().round(4), "lon": lo.ravel().round(4)})
    pts.insert(0, "point_id", [f"G{i:03d}" for i in range(len(pts))])
    return pts


def nearest_point(pts: pd.DataFrame, lat, lon) -> np.ndarray:
    d = (np.asarray(lat)[:, None] - pts.lat.values[None]) ** 2 + \
        ((np.asarray(lon)[:, None] - pts.lon.values[None]) * np.cos(np.radians(30.5))) ** 2
    return pts.point_id.values[d.argmin(axis=1)]


def main() -> None:
    cfg = load_config()
    rr = cfg["region_rain"]
    pts = region_points(cfg["region"]["bbox"], rr["grid_step_deg"])
    cells = pd.read_parquet(INTERIM / "cells.parquet", columns=["lat", "lon"])
    needed = set(nearest_point(pts, cells.lat, cells.lon))
    pts = pts[pts.point_id.isin(needed)].reset_index(drop=True)
    pts.to_parquet(INTERIM / "region_rain_points.parquet", index=False)

    print(f"Fetching daily rain for {len(pts)} region points, {rr['start_date']} -> {rr['end_date']} ...")
    frames = []
    for i, p in enumerate(pts.itertuples(), 1):
        cached = (RAIN_DIR / f"{p.lat:.2f}_{p.lon:.2f}_{rr['start_date']}_{rr['end_date']}.parquet").exists()
        try:
            df = fetch_point(p.lat, p.lon, rr["start_date"], rr["end_date"])
        except LongRateLimit as e:
            raise SystemExit(f"\nOpen-Meteo quota reached: {e}\nProgress saved ({i - 1}/{len(pts)}). "
                             "Re-run `python run_week2.py 3` later; it resumes.")
        frames.append(df.assign(point_id=p.point_id))
        print(f"  {'cached ' if cached else 'fetched'} {i}/{len(pts)}")
        if not cached:
            time.sleep(3)
    rain = add_rain_windows(pd.concat(frames, ignore_index=True)[["point_id", "date", "rain_mm"]])
    rain.to_parquet(INTERIM / "region_rain.parquet", index=False)
    print(f"Saved {len(rain):,} rows; max 1-day {rain.rain_mm.max():.0f} mm, max 3-day {rain.rain_3d.max():.0f} mm")


if __name__ == "__main__":
    main()
