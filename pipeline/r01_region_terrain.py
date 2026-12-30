"""Week 2 / step 1 — Terrain features for every ~1 km cell across Garhwal.

Why a region and not just the road: only 17 landslides sit within 500 m of our road, far too few
to learn from. Thousands are mapped across Garhwal. The model learns "what kind of ground fails"
from the whole region, then we apply it to the road.

DEM: Copernicus GLO-90 (falls back to GLO-30). Streams: computed from the DEM itself
(where water collects). Roads: OpenStreetMap, optional if every Overpass server is down.
Output: data/interim/cells.parquet, data/interim/cell_grid.json, data/interim/region_dem_utm.tif
"""
from __future__ import annotations

import math
import os
import time

import geopandas as gpd
import numpy as np
import osmnx as ox
import pandas as pd
import rasterio
from rasterio.features import rasterize
from scipy.ndimage import distance_transform_edt

from common import INTERIM, get_with_retry, load_config
from grid import CellGrid, cell_id
from s02_terrain import DEM_DIR, SOURCES, derive_layers, mosaic_to_utm, tile_name

STATIC_FEATURES = [
    "elev_mean", "relief", "slope_mean", "slope_p90", "steep_frac_30",
    "curv_mean", "concave_frac", "aspect_sin", "aspect_cos", "dist_river_m", "dist_road_m",
]


def download_region_tiles(bbox, prefer: str = "copernicus_glo90") -> list:
    order = [prefer] + [s for s in SOURCES if s != prefer]
    min_lon, min_lat, max_lon, max_lat = bbox
    paths = []
    for lat in range(math.floor(min_lat), math.floor(max_lat) + 1):
        for lon in range(math.floor(min_lon), math.floor(max_lon) + 1):
            for src in order:
                host, code = SOURCES[src]
                name = tile_name(lat, lon, code)
                out = DEM_DIR / f"{name}.tif"
                if out.exists():
                    paths.append(out)
                    break
                try:
                    r = get_with_retry(f"{host}/{name}/{name}.tif", stream=True, retries=2)
                except RuntimeError:
                    continue
                with open(out, "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
                print(f"  got {name} ({src})")
                paths.append(out)
                break
            else:
                print(f"  WARNING: no DEM tile for lat {lat}, lon {lon}")
    return paths


def blocks(a: np.ndarray, k: int) -> np.ndarray:
    """(H, W) -> (H//k, W//k, k*k): the pixels of each cell, ready to aggregate."""
    h, w = (a.shape[0] // k) * k, (a.shape[1] // k) * k
    return a[:h, :w].reshape(h // k, k, w // k, k).swapaxes(1, 2).reshape(h // k, w // k, k * k)


def distance_raster(geoms, shape, transform, res: float) -> np.ndarray:
    """Metres from every pixel to the nearest geometry (rivers / roads)."""
    geoms = [g for g in geoms if g is not None and not g.is_empty]
    if not geoms:
        return np.full(shape, np.nan, dtype="float32")
    hit = rasterize(((g, 1) for g in geoms), out_shape=shape, transform=transform,
                    all_touched=True, dtype="uint8").astype(bool)
    return (distance_transform_edt(~hit) * res).astype("float32")


def aggregate(layers: dict[str, np.ndarray], k: int, min_valid: float = 0.5) -> pd.DataFrame:
    elev = blocks(layers["elev"], k)
    valid = np.isfinite(elev).mean(axis=2)
    with np.errstate(all="ignore"):
        slope = blocks(layers["slope"], k)
        curv = blocks(layers["curv"], k)
        asp = np.radians(blocks(layers["aspect"], k))
        feats = {
            "elev_mean": np.nanmean(elev, axis=2),
            "relief": np.nanmax(elev, axis=2) - np.nanmin(elev, axis=2),
            "slope_mean": np.nanmean(slope, axis=2),
            "slope_p90": np.nanpercentile(slope, 90, axis=2),
            "steep_frac_30": np.nanmean(slope > 30, axis=2),
            "curv_mean": np.nanmean(curv, axis=2),
            "concave_frac": np.nanmean(curv < -0.5, axis=2),
            "aspect_sin": np.nanmean(np.sin(asp), axis=2),
            "aspect_cos": np.nanmean(np.cos(asp), axis=2),
            "dist_river_m": np.nanmin(blocks(layers["dist_river"], k), axis=2),
            "dist_road_m": np.nanmin(blocks(layers["dist_road"], k), axis=2),
        }
    rows, cols = np.indices(valid.shape)
    df = pd.DataFrame({"row": rows.ravel(), "col": cols.ravel(), "valid_frac": valid.ravel()})
    for name, arr in feats.items():
        df[name] = arr.ravel().astype("float32")
    return df[df.valid_frac >= min_valid].reset_index(drop=True)


# The main Overpass server rate-limits and sometimes stops answering for minutes. Pieces already
# downloaded are cached, so retrying is cheap; if the main server stays down, use public mirrors.
OVERPASS_SERVERS = ["https://overpass-api.de/api", "https://overpass.kumi.systems/api",
                    "https://overpass.private.coffee/api"]


NEIGHBOURS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def stream_mask(dem: np.ndarray, res: float, min_area_km2: float = 1.0) -> np.ndarray:
    """Streams from the terrain alone (D8 flow accumulation): every pixel drains to its steepest
    lower neighbour; a pixel is a stream once at least `min_area_km2` of land drains through it.
    No network needed, covers every gully OSM never mapped. Pits simply end a flow path, which
    is fine for a distance-to-drainage feature in steep terrain."""
    h, w = dem.shape
    z = np.where(np.isfinite(dem), dem, -1e6)          # no-data counts as an outlet
    zp = np.pad(z, 1, constant_values=-1e6)             # so does the map edge
    rows, cols = np.indices((h, w))
    best = np.zeros((h, w))
    rec = np.full(h * w, -1, dtype=np.int64)
    for dr, dc in NEIGHBOURS:
        drop = (z - zp[1 + dr:1 + dr + h, 1 + dc:1 + dc + w]) / (res * math.hypot(dr, dc))
        better = drop > best
        best[better] = drop[better]
        r, c = rows + dr, cols + dc
        inside = (r >= 0) & (r < h) & (c >= 0) & (c < w)
        target = np.where(inside, r * w + c, -1)
        rec[better.ravel()] = target.ravel()[better.ravel()]
    acc = np.ones(h * w)
    order = np.argsort(z.ravel(), kind="stable")[::-1]   # high to low: receivers come after donors
    rec_l, acc_l = rec.tolist(), acc.tolist()
    for i in order.tolist():
        j = rec_l[i]
        if j >= 0:
            acc_l[j] += acc_l[i]
    area_km2 = np.asarray(acc_l).reshape(h, w) * res * res / 1e6
    return (area_km2 >= min_area_km2) & np.isfinite(dem)


def osm_lines(bbox, tags: dict, attempts_per_server: int = 2) -> gpd.GeoSeries | None:
    min_lon, min_lat, max_lon, max_lat = bbox
    last: Exception | None = None
    for server in OVERPASS_SERVERS:
        ox.settings.overpass_url = server
        for attempt in range(1, attempts_per_server + 1):
            try:
                g = ox.features_from_bbox(bbox=(min_lon, min_lat, max_lon, max_lat), tags=tags)
                g = g[g.geom_type.isin(["LineString", "MultiLineString"])]
                return g.geometry
            except Exception as e:  # noqa: BLE001  (timeouts, 429s, 504s all look different)
                last = e
                print(f"  {server} failed ({type(e).__name__}); "
                      f"{'retrying in 90 s' if attempt < attempts_per_server else 'trying next server'} ...")
                if attempt < attempts_per_server:
                    time.sleep(90)
    print(f"  WARNING: all Overpass servers failed ({type(last).__name__}). Continuing without this layer.")
    return None


def main() -> None:
    cfg = load_config()
    rc, crs = cfg["region"], cfg["metric_crs"]
    res, k = float(rc["dem_res_m"]), int(round(rc["cell_m"] / rc["dem_res_m"]))

    print("Downloading region DEM tiles ...")
    tiles = download_region_tiles(rc["bbox"])
    dem_path = mosaic_to_utm(tiles, rc["bbox"], crs, INTERIM / "region_dem_utm.tif", res=res)
    with rasterio.open(dem_path) as ds:
        dem, transform = ds.read(1), ds.transform
    layers = derive_layers(dem, res)

    print("Streams from the DEM (flow accumulation) ...")
    streams = stream_mask(dem, res, rc.get("stream_min_area_km2", 1.0))
    print(f"  {streams.mean():.1%} of pixels are streams (catchment >= {rc.get('stream_min_area_km2', 1.0)} km²)")
    layers["dist_river"] = (distance_transform_edt(~streams) * res).astype("float32")

    print("Roads from OpenStreetMap (cached after the first run) ...")
    skip = os.environ.get("LRR_SKIP_ROADS") == "1"
    roads = None if skip else osm_lines(rc["bbox"], {"highway": rc["osm_road_types"]})
    if skip:
        print("  skipped (LRR_SKIP_ROADS=1)")
    if roads is None:
        layers["dist_road"] = np.full(dem.shape, np.nan, dtype="float32")   # XGBoost handles missing values
    else:
        roads = roads.to_crs(crs)
        print(f"  {len(roads)} road lines")
        layers["dist_road"] = distance_raster(roads.values, dem.shape, transform, res)

    cells = aggregate(layers, k)
    grid = CellGrid(left=transform.c, top=transform.f, size=res * k,
                    n_rows=dem.shape[0] // k, n_cols=dem.shape[1] // k, crs=crs)
    grid.save(INTERIM / "cell_grid.json")

    x, y = grid.rc_to_xy(cells.row, cells.col)
    lonlat = gpd.GeoSeries(gpd.points_from_xy(x, y), crs=crs).to_crs("EPSG:4326")
    cells.insert(0, "cell_id", cell_id(cells.row, cells.col))
    cells["x"], cells["y"], cells["lon"], cells["lat"] = x, y, lonlat.x.values, lonlat.y.values
    cells.to_parquet(INTERIM / "cells.parquet", index=False)
    print(f"Saved {len(cells):,} cells ({grid.n_rows} x {grid.n_cols} grid, {grid.size:.0f} m)")
    print(cells[STATIC_FEATURES].describe().T[["mean", "min", "max"]].round(1))


if __name__ == "__main__":
    main()
