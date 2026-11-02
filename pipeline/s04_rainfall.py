"""Step 4 — Historical daily rainfall (ERA5 via Open-Meteo archive, free, no key)
on a grid along the corridor, plus antecedent-rain windows.

Output: data/interim/rain_points.parquet   (grid point id, lat, lon)
        data/interim/segment_rain_point.parquet  (segment -> nearest grid point)
        data/interim/rain_daily.parquet    (point_id, date, rain_mm, rain_3d, rain_7d, ...)
"""
from __future__ import annotations

import time

import geopandas as gpd
import numpy as np
import pandas as pd
import requests

from common import INTERIM, RAW, load_config

ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
RAIN_DIR = RAW / "rain"          # one cached file per grid point -> re-runs resume, nothing re-downloaded
RAIN_DIR.mkdir(parents=True, exist_ok=True)


class LongRateLimit(Exception):
    """Hourly/daily Open-Meteo quota hit: stop and resume later."""


def grid_points(segs: gpd.GeoDataFrame, step: float) -> gpd.GeoDataFrame:
    """Snap segment centroids to a grid -> only the grid cells the road actually touches."""
    c = gpd.GeoSeries(segs.geometry.centroid, crs=segs.crs).to_crs("EPSG:4326")
    snapped = pd.DataFrame({"lat": (c.y / step).round() * step, "lon": (c.x / step).round() * step})
    pts = snapped.drop_duplicates().round(4).reset_index(drop=True)
    pts.insert(0, "point_id", [f"R{i:03d}" for i in range(len(pts))])
    return gpd.GeoDataFrame(pts, geometry=gpd.points_from_xy(pts.lon, pts.lat), crs="EPSG:4326")


def fetch_point(lat: float, lon: float, start: str, end: str) -> pd.DataFrame:
    out = RAIN_DIR / f"{lat:.2f}_{lon:.2f}_{start}_{end}.parquet"
    if out.exists():
        return pd.read_parquet(out)
    params = {"latitude": lat, "longitude": lon, "start_date": start, "end_date": end,
              "daily": "precipitation_sum", "timezone": "Asia/Kolkata"}
    for attempt in range(6):
        try:
            r = requests.get(ARCHIVE, params=params, timeout=300)
        except requests.RequestException as e:
            print(f"  network error ({e}), retrying in 10s ...")
            time.sleep(10)
            continue
        if r.status_code == 429:
            try:
                reason = r.json().get("reason", "")
            except ValueError:
                reason = r.text[:200]
            if "hour" in reason.lower() or "day" in reason.lower() or "tomorrow" in reason.lower():
                raise LongRateLimit(reason)
            print(f"  rate limited ({reason or 'per-minute'}), waiting 65s ...")
            time.sleep(65)
            continue
        r.raise_for_status()
        d = r.json()["daily"]
        df = pd.DataFrame({"date": pd.to_datetime(d["time"]), "rain_mm": d["precipitation_sum"]})
        df.to_parquet(out, index=False)
        return df
    raise RuntimeError(f"Open-Meteo failed 6 times for ({lat}, {lon})")


def fetch_daily(pts: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    frames = []
    for i, row in enumerate(pts.itertuples(), 1):
        cached = (RAIN_DIR / f"{row.lat:.2f}_{row.lon:.2f}_{start}_{end}.parquet").exists()
        try:
            df = fetch_point(row.lat, row.lon, start, end)
        except LongRateLimit as e:
            raise SystemExit(
                f"\nOpen-Meteo quota reached: {e}\n"
                f"Progress is saved ({i - 1}/{len(pts)} points). "
                "Re-run `python run_week1.py 4 5` later and it will resume.")
        frames.append(df.assign(point_id=row.point_id))
        print(f"  {'cached ' if cached else 'fetched'} {i}/{len(pts)} points")
        if not cached:
            time.sleep(3)  # be polite to the free API
    return pd.concat(frames, ignore_index=True)[["point_id", "date", "rain_mm"]]


def add_windows(df: pd.DataFrame, windows: list[int]) -> pd.DataFrame:
    df = df.sort_values(["point_id", "date"]).copy()
    df["rain_mm"] = df["rain_mm"].fillna(0.0)
    g = df.groupby("point_id")["rain_mm"]
    for w in windows:
        if w == 1:
            continue
        df[f"rain_{w}d"] = g.transform(lambda s, w=w: s.rolling(w, min_periods=1).sum())
    # simple antecedent precipitation index (decaying memory of past rain)
    k = 0.9
    df["api_k09"] = g.transform(
        lambda s: pd.Series(_api(s.to_numpy(), k), index=s.index))
    return df


def _api(x: np.ndarray, k: float) -> np.ndarray:
    out = np.zeros_like(x, dtype=float)
    for i, v in enumerate(x):
        out[i] = v + (k * out[i - 1] if i else 0)
    return out


def main() -> None:
    cfg = load_config()
    rc = cfg["rainfall"]
    segs = gpd.read_file(INTERIM / "segments.gpkg", layer="segments")
    pts = grid_points(segs, rc["grid_step_deg"])
    pd.DataFrame(pts.drop(columns="geometry")).to_parquet(INTERIM / "rain_points.parquet", index=False)

    crs = cfg["metric_crs"]
    nearest = gpd.sjoin_nearest(segs[["segment_id", "geometry"]].to_crs(crs),
                                pts.to_crs(crs)[["point_id", "geometry"]], how="left")
    nearest[["segment_id", "point_id"]].drop_duplicates("segment_id").to_parquet(
        INTERIM / "segment_rain_point.parquet", index=False)

    print(f"Fetching daily rain for {len(pts)} grid points, {rc['start_date']} -> {rc['end_date']} ...")
    daily = fetch_daily(pts, rc["start_date"], rc["end_date"])
    daily = add_windows(daily, rc["windows_days"])
    daily.to_parquet(INTERIM / "rain_daily.parquet", index=False)

    monsoon = daily[daily.date.dt.month.isin([6, 7, 8, 9])]
    print(f"Saved {len(daily):,} rows. Mean daily rain (Jun–Sep): {monsoon.rain_mm.mean():.1f} mm, "
          f"max 1-day: {daily.rain_mm.max():.0f} mm")


if __name__ == "__main__":
    main()
