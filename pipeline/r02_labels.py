"""Week 2 / step 2 — Landslide labels for the region.

Two kinds of label, for the two models (see ml/README.md):
  * WHERE landslides happen (susceptibility): every cell touched by a mapped landslide.
    Sources: GSI Bhukosh inventory (thousands, mostly undated) + precise NASA points.
  * WHEN they happen (rain trigger): landslides with a known DATE.
    Sources: NASA GLC (+ optional COOLR CSVs) and any GSI records that carry a date.

Output: data/interim/inventory_cells.parquet, data/interim/dated_events.parquet,
        data/interim/gsi_landslides.gpkg (for the sanity map)
"""
from __future__ import annotations

import re
import zipfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio

from common import DATA, INTERIM, find_col, load_config
from grid import CellGrid, cell_id
from s03_landslides import load_glc

VECTOR_EXT = {".shp", ".kml", ".geojson", ".json", ".gpkg", ".gml"}
DATE_COLS = ("event_date", "ls_date", "date_occ", "occ_date", "dt_occ", "date_of_oc",
             "date", "eventdate", "doo")


def accuracy_km(v) -> float:
    """'5km' -> 5, '1km' -> 1, 'exact' -> 0.1, unknown -> inf."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return np.inf
    s = str(v).strip().lower()
    if s in {"exact", "precise"}:
        return 0.1
    m = re.search(r"([\d.]+)\s*(km|m)?", s)
    if not m:
        return np.inf
    num = float(m.group(1))
    return num / 1000 if m.group(2) == "m" else num


def _extract(path: Path, out_root: Path) -> Path:
    dest = out_root / path.stem
    if not dest.exists():
        with zipfile.ZipFile(path) as z:
            z.extractall(dest)
        for inner in dest.rglob("*"):          # zips inside zips (Bhukosh does this)
            if inner.suffix.lower() in {".zip", ".kmz"}:
                _extract(inner, dest)
    return dest


def load_gsi(gsi_dir: Path, bbox) -> gpd.GeoDataFrame:
    if not gsi_dir.exists() or not any(gsi_dir.iterdir()):
        print(f"  no GSI files in {gsi_dir} (skipping; NASA labels only)")
        return gpd.GeoDataFrame(columns=["date", "geometry"], geometry="geometry", crs="EPSG:4326")
    work = INTERIM / "gsi_extracted"
    work.mkdir(exist_ok=True)
    roots = [gsi_dir]
    for p in gsi_dir.rglob("*"):
        if p.suffix.lower() in {".zip", ".kmz"}:
            roots.append(_extract(p, work))
    frames = []
    for root in roots:
        for p in root.rglob("*"):
            if p.suffix.lower() not in VECTOR_EXT:
                continue
            try:
                layers = [row[0] for row in pyogrio.list_layers(p)]
            except Exception as e:  # noqa: BLE001
                print(f"  skip {p.name}: {e}")
                continue
            for layer in layers:
                try:
                    g = gpd.read_file(p, layer=layer)
                except Exception as e:  # noqa: BLE001
                    print(f"  skip {p.name}:{layer}: {e}")
                    continue
                if g.empty or g.crs is None and g.total_bounds[0] > 180:
                    continue
                g = g.set_crs("EPSG:4326", allow_override=False) if g.crs is None else g.to_crs("EPSG:4326")
                dcol = find_col(g.columns, *DATE_COLS)
                g["date"] = (pd.to_datetime(g[dcol], errors="coerce", format="mixed", dayfirst=True)
                             if dcol else pd.NaT)
                g["gsi_file"] = p.name
                frames.append(g[["date", "gsi_file", "geometry"]])
                print(f"  {p.name}:{layer} -> {len(g)} features ({g.geom_type.mode().iat[0]})")
    if not frames:
        print("  WARNING: GSI folder has files but no readable vector layers")
        return gpd.GeoDataFrame(columns=["date", "geometry"], geometry="geometry", crs="EPSG:4326")
    gsi = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs="EPSG:4326")
    gsi = gsi[gsi.geometry.notna() & ~gsi.geometry.is_empty]
    gsi = gsi.cx[bbox[0]:bbox[2], bbox[1]:bbox[3]]
    # the same slide often appears in two downloads (district + state layers)
    gsi = gsi.loc[~gsi.geometry.bounds.round(5).duplicated()] if len(gsi) else gsi
    return gsi.reset_index(drop=True)


def load_coolr_csvs(coolr_dir: Path, bbox) -> pd.DataFrame:
    rows = []
    for p in sorted(coolr_dir.glob("*.csv")) if coolr_dir.exists() else []:
        df = pd.read_csv(p, low_memory=False)
        lat, lon = find_col(df.columns, "latitude", "lat"), find_col(df.columns, "longitude", "lon", "lng")
        date = find_col(df.columns, "event_date", "ev_date", "date")
        if not (lat and lon):
            print(f"  skip {p.name}: no lat/lon columns")
            continue
        acc = find_col(df.columns, "location_accuracy", "loc_acc")
        rows.append(pd.DataFrame({
            "date": pd.to_datetime(df[date], errors="coerce", format="mixed") if date else pd.NaT,
            "lat": df[lat], "lon": df[lon],
            "acc_km": df[acc].map(accuracy_km) if acc else 1.0,
            "source": "COOLR"}))
        print(f"  {p.name}: {len(df)} rows")
    if not rows:
        return pd.DataFrame(columns=["date", "lat", "lon", "acc_km", "source"])
    out = pd.concat(rows, ignore_index=True)
    return out[out.lon.between(bbox[0], bbox[2]) & out.lat.between(bbox[1], bbox[3])]


def main() -> None:
    cfg = load_config()
    lc, bbox, crs = cfg["labels"], cfg["region"]["bbox"], cfg["metric_crs"]
    grid = CellGrid.load(INTERIM / "cell_grid.json")

    print("GSI inventory ...")
    gsi = load_gsi(DATA / lc["gsi_dir"], bbox)
    if len(gsi):
        gsi.to_file(INTERIM / "gsi_landslides.gpkg", layer="gsi")

    print("NASA GLC ...")
    glc = load_glc(bbox)
    nasa = pd.DataFrame({"date": glc.date, "lat": glc.lat, "lon": glc.lon,
                         "acc_km": glc.loc_accuracy.map(accuracy_km), "source": "GLC"})
    print("Optional COOLR CSVs ...")
    nasa = pd.concat([nasa, load_coolr_csvs(DATA / lc["coolr_dir"], bbox)], ignore_index=True)

    # ---- WHERE: cells touched by a landslide ----
    gsi_mask = grid.burn(gsi.to_crs(crs).geometry.values) if len(gsi) else grid.burn([])
    precise = nasa[nasa.acc_km <= lc["nasa_max_accuracy_km"]]
    px, py = gpd.GeoSeries(gpd.points_from_xy(precise.lon, precise.lat), crs="EPSG:4326").to_crs(crs).pipe(
        lambda s: (s.x.values, s.y.values))
    r, c, inside = grid.xy_to_rc(px, py)
    nasa_mask = np.zeros_like(gsi_mask)
    nasa_mask[r[inside], c[inside]] = True
    rr, cc = np.nonzero(gsi_mask | nasa_mask)
    inv = pd.DataFrame({"cell_id": cell_id(rr, cc), "row": rr, "col": cc,
                        "gsi": gsi_mask[rr, cc], "nasa": nasa_mask[rr, cc]})
    inv.to_parquet(INTERIM / "inventory_cells.parquet", index=False)
    print(f"Landslide cells: {len(inv):,}  (GSI {inv.gsi.sum():,}, precise NASA {inv.nasa.sum():,})")

    # ---- WHEN: dated events ----
    gd = gsi[gsi.date.notna()] if len(gsi) else gsi
    rp = gd.geometry.representative_point() if len(gd) else gpd.GeoSeries([], crs="EPSG:4326")
    gsi_dated = pd.DataFrame({"date": gd.date, "lat": rp.y, "lon": rp.x,
                              "acc_km": 0.5, "source": "GSI"})
    ev = pd.concat([nasa, gsi_dated], ignore_index=True).dropna(subset=["date"])
    ev["date"] = pd.to_datetime(ev.date).dt.tz_localize(None).dt.normalize()
    ev = ev[(ev.acc_km <= 10)]
    # same day + same ~1 km spot = one event (GSI and NASA often report the same slide)
    key = ev.date.dt.strftime("%Y-%m-%d") + "_" + ev.lat.round(2).astype(str) + "_" + ev.lon.round(2).astype(str)
    ev = ev.assign(_k=key).sort_values("acc_km").drop_duplicates("_k").drop(columns="_k")
    ev = ev.sort_values("date").reset_index(drop=True)
    ev.insert(0, "event_id", [f"D{i:04d}" for i in range(len(ev))])
    ev.to_parquet(INTERIM / "dated_events.parquet", index=False)
    print(f"Dated events (location within 10 km): {len(ev)}  by source {ev.source.value_counts().to_dict()}")
    if len(ev):
        print("  by year:", ev.date.dt.year.value_counts().sort_index().to_dict())
    if len(inv) < 200:
        print("\nNOTE: few landslide cells. Add the GSI inventory to data/raw/gsi/ for a much better model.")


if __name__ == "__main__":
    main()
