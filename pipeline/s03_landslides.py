"""Step 3 — Pull historical landslide events for the corridor and match them to road segments.

Sources:
  - NASA Global Landslide Catalog export (CSV, 2007–2016)
  - NASA COOLR event points (ArcGIS REST, newer events incl. citizen reports)
Output: data/interim/landslides.gpkg, data/interim/segment_events.parquet
"""
from __future__ import annotations

import io

import geopandas as gpd
import pandas as pd
import requests

from common import INTERIM, RAW, find_col, get_with_retry, load_config

GLC_CSV = ("https://data.nasa.gov/docs/legacy/Global_Landslide_Catalog_Export/"
           "Global_Landslide_Catalog_Export_rows.csv")
COOLR_QUERY = ("https://gis.earthdata.nasa.gov/gis05/rest/services/Landslides/"
               "COOLR_Events_Points/MapServer/0/query")


def load_glc(bbox) -> gpd.GeoDataFrame:
    cache = RAW / "glc_export.csv"
    if not cache.exists():
        print("Downloading NASA GLC export ...")
        cache.write_bytes(get_with_retry(GLC_CSV).content)
    df = pd.read_csv(cache, low_memory=False)
    lat, lon = find_col(df.columns, "latitude"), find_col(df.columns, "longitude")
    date = find_col(df.columns, "event_date", "date")
    trig = find_col(df.columns, "landslide_trigger", "trigger")
    size = find_col(df.columns, "landslide_size", "size")
    acc = find_col(df.columns, "location_accuracy")
    out = pd.DataFrame({
        "date": pd.to_datetime(df[date], errors="coerce", format="mixed"),
        "lat": df[lat], "lon": df[lon],
        "trigger": df[trig] if trig else None,
        "size": df[size] if size else None,
        "loc_accuracy": df[acc] if acc else None,
        "source": "GLC",
    })
    return _clip(out, bbox)


def _coolr_get(params: dict) -> dict:
    """One COOLR request; raises with the server's actual reason so failures are debuggable."""
    try:
        r = requests.get(COOLR_QUERY, params=params, timeout=120)
    except requests.RequestException as e:
        raise RuntimeError(f"network error: {e}") from e
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
    try:
        js = r.json()
    except ValueError as e:
        raise RuntimeError(f"not JSON: {r.text[:300]}") from e
    if "error" in js:
        raise RuntimeError(f"ArcGIS error: {js['error']}")
    return js


def load_coolr(bbox) -> gpd.GeoDataFrame:
    print("Querying NASA COOLR ...")
    min_lon, min_lat, max_lon, max_lat = bbox
    base = {
        "where": "1=1", "outFields": "*", "f": "geojson", "outSR": 4326, "inSR": 4326,
        "geometry": f"{min_lon},{min_lat},{max_lon},{max_lat}",
        "geometryType": "esriGeometryEnvelope", "spatialRel": "esriSpatialRelIntersects",
    }
    feats, offset = [], 0
    try:
        while True:
            page = _coolr_get({**base, "resultOffset": offset, "resultRecordCount": 1000})
            batch = page.get("features", [])
            feats += batch
            if len(batch) < 1000:
                break
            offset += 1000
    except RuntimeError as e:
        print(f"  COOLR paged query failed: {e}")
        print("  retrying without paging ...")
        try:
            feats = _coolr_get(base).get("features", [])
        except RuntimeError as e2:
            print(f"  COOLR unavailable: {e2}\n  continuing with GLC only")
            feats = []
    if not feats:
        return gpd.GeoDataFrame(columns=["date", "lat", "lon", "source", "geometry"],
                                geometry="geometry", crs="EPSG:4326")
    gdf = gpd.GeoDataFrame.from_features(feats, crs="EPSG:4326")
    gdf.drop(columns="geometry").to_csv(RAW / "coolr_raw.csv", index=False)  # keep for inspection
    date = find_col(gdf.columns, "event_date", "ev_date", "date")
    raw_dates = gdf[date] if date else pd.Series([None] * len(gdf))
    # ArcGIS dates are often epoch milliseconds
    if pd.api.types.is_numeric_dtype(raw_dates):
        dates = pd.to_datetime(raw_dates, unit="ms", errors="coerce")
    else:
        dates = pd.to_datetime(raw_dates, errors="coerce")
    out = pd.DataFrame({
        "date": dates.dt.tz_localize(None) if dates.dt.tz is not None else dates,
        "lat": gdf.geometry.y, "lon": gdf.geometry.x,
        "trigger": gdf[find_col(gdf.columns, "trigger", "ls_trigger")] if find_col(gdf.columns, "trigger", "ls_trigger") else None,
        "size": gdf[find_col(gdf.columns, "ls_size", "size")] if find_col(gdf.columns, "ls_size", "size") else None,
        "loc_accuracy": gdf[find_col(gdf.columns, "loc_acc", "location_accuracy")] if find_col(gdf.columns, "loc_acc", "location_accuracy") else None,
        "source": "COOLR",
    })
    return _clip(out, bbox)


def _clip(df: pd.DataFrame, bbox) -> gpd.GeoDataFrame:
    min_lon, min_lat, max_lon, max_lat = bbox
    df = df.dropna(subset=["lat", "lon"])
    df = df[df.lon.between(min_lon, max_lon) & df.lat.between(min_lat, max_lat)]
    return gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.lon, df.lat), crs="EPSG:4326")


def dedupe(ev: gpd.GeoDataFrame, crs: str, dist_m: float = 300) -> gpd.GeoDataFrame:
    """Same day + within dist_m => same event (GLC is a subset of COOLR)."""
    ev = ev.to_crs(crs).sort_values("source", ascending=False).reset_index(drop=True)  # prefer GLC row
    keep = []
    for i, row in ev.iterrows():
        dup = any(
            pd.notna(row.date) and pd.notna(ev.at[j, "date"])
            and row.date.normalize() == ev.at[j, "date"].normalize()
            and row.geometry.distance(ev.at[j, "geometry"]) < dist_m
            for j in keep
        )
        if not dup:
            keep.append(i)
    return ev.loc[keep].reset_index(drop=True)


def main() -> None:
    cfg = load_config()
    crs, bbox = cfg["metric_crs"], cfg["bbox"]
    start = pd.Timestamp(f"{cfg['landslides']['start_year']}-01-01")

    ev = pd.concat([load_glc(bbox), load_coolr(bbox)], ignore_index=True)
    ev = gpd.GeoDataFrame(ev, geometry="geometry", crs="EPSG:4326")
    ev["date"] = pd.to_datetime(ev["date"], errors="coerce", format="mixed")
    if getattr(ev["date"].dt, "tz", None) is not None:
        ev["date"] = ev["date"].dt.tz_localize(None)
    ev = ev[ev.date.isna() | (ev.date >= start)]
    ev = dedupe(ev, crs)
    ev.insert(0, "event_id", [f"E{i:04d}" for i in range(len(ev))])
    ev.to_file(INTERIM / "landslides.gpkg", layer="events")
    print(f"{len(ev)} unique events in bbox  "
          f"(dated: {ev.date.notna().sum()}, by source: {ev.source.value_counts().to_dict()})")

    segs = gpd.read_file(INTERIM / "segments.gpkg", layer="segments").to_crs(crs)
    matched = gpd.sjoin_nearest(
        ev[["event_id", "date", "source", "trigger", "size", "geometry"]],
        segs[["segment_id", "geometry"]],
        how="inner", max_distance=cfg["landslides"]["match_distance_m"], distance_col="dist_m",
    ).drop(columns="index_right")
    pd.DataFrame(matched.drop(columns="geometry")).to_parquet(
        INTERIM / "segment_events.parquet", index=False)

    print(f"{len(matched)} events matched to {matched.segment_id.nunique()} segments "
          f"(within {cfg['landslides']['match_distance_m']} m)")
    if len(matched):
        print("Events per year:\n", matched.date.dt.year.value_counts().sort_index().to_string())
        print("Events per month (monsoon check):\n",
              matched.date.dt.month.value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
