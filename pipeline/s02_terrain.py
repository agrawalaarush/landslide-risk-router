"""Step 2 — Download DEM tiles, derive slope/aspect/curvature, and compute
static terrain features per road segment.

DEM: Copernicus GLO-30 (public AWS bucket, no account needed); falls back to GLO-90.
Output: data/raw/dem/*.tif, data/interim/dem_utm.tif, data/interim/terrain_features.parquet
"""
from __future__ import annotations

import math

import geopandas as gpd
import numpy as np
import osmnx as ox
import pandas as pd
import rasterio
from rasterio.mask import mask
from rasterio.merge import merge
from rasterio.warp import Resampling, calculate_default_transform, reproject
from tqdm import tqdm

from common import INTERIM, RAW, get_with_retry, load_config

DEM_DIR = RAW / "dem"
DEM_DIR.mkdir(exist_ok=True)

SOURCES = {
    # (bucket host, resolution code)
    "copernicus_glo30": ("https://copernicus-dem-30m.s3.amazonaws.com", "10"),
    "copernicus_glo90": ("https://copernicus-dem-90m.s3.amazonaws.com", "30"),
}


def tile_name(lat: int, lon: int, res_code: str) -> str:
    ns = "N" if lat >= 0 else "S"
    ew = "E" if lon >= 0 else "W"
    return f"Copernicus_DSM_COG_{res_code}_{ns}{abs(lat):02d}_00_{ew}{abs(lon):03d}_00_DEM"


def download_tiles(bbox) -> list:
    min_lon, min_lat, max_lon, max_lat = bbox
    paths = []
    for lat in range(math.floor(min_lat), math.floor(max_lat) + 1):
        for lon in range(math.floor(min_lon), math.floor(max_lon) + 1):
            for src, (host, code) in SOURCES.items():
                name = tile_name(lat, lon, code)
                out = DEM_DIR / f"{name}.tif"
                if out.exists():
                    paths.append(out)
                    break
                try:
                    r = get_with_retry(f"{host}/{name}/{name}.tif", stream=True, retries=2)
                except RuntimeError:
                    print(f"  {name} not in {src}, trying next source")
                    continue
                with open(out, "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
                print(f"  got {name} from {src}")
                paths.append(out)
                break
            else:
                print(f"  WARNING: no DEM tile for lat {lat}, lon {lon}")
    return paths


def mosaic_to_utm(paths, bbox, dst_crs, out_path, res=30.0):
    srcs = [rasterio.open(p) for p in paths]
    arr, transform = merge(srcs, bounds=bbox)
    profile = srcs[0].profile
    for s in srcs:
        s.close()

    src_crs = profile["crs"]
    h, w = arr.shape[1:]
    left, top = transform * (0, 0)
    right, bottom = transform * (w, h)
    dst_t, dw, dh = calculate_default_transform(src_crs, dst_crs, w, h,
                                                left, bottom, right, top, resolution=res)
    dst = np.full((dh, dw), np.nan, dtype="float32")
    reproject(arr[0].astype("float32"), dst, src_transform=transform, src_crs=src_crs,
              dst_transform=dst_t, dst_crs=dst_crs, resampling=Resampling.bilinear,
              src_nodata=profile.get("nodata"), dst_nodata=np.nan)
    profile.update(driver="GTiff", height=dh, width=dw, transform=dst_t, crs=dst_crs,
                   dtype="float32", nodata=np.nan, count=1, compress="deflate", tiled=True)
    with rasterio.open(out_path, "w", **profile) as dst_ds:
        dst_ds.write(dst, 1)
    return out_path


def derive_layers(dem: np.ndarray, res: float) -> dict[str, np.ndarray]:
    dzdy, dzdx = np.gradient(dem, res)               # rows go north->south
    slope = np.degrees(np.arctan(np.hypot(dzdx, dzdy)))
    aspect = (np.degrees(np.arctan2(-dzdx, dzdy)) + 360) % 360   # 0 = north, clockwise
    d2x = np.gradient(dzdx, res, axis=1)
    d2y = np.gradient(dzdy, res, axis=0)
    curvature = -(d2x + d2y) * 100                    # + = convex, - = concave (hollows)
    return {"elev": dem, "slope": slope, "aspect": aspect, "curv": curvature}


def write_layer(arr, ref_profile, path):
    with rasterio.open(path, "w", **ref_profile) as ds:
        ds.write(arr.astype("float32"), 1)


def zonal(raster_path, geoms, stats):
    out = []
    with rasterio.open(raster_path) as ds:
        for geom in geoms:
            try:
                data, _ = mask(ds, [geom], crop=True, filled=True, nodata=np.nan)
                v = data[0][~np.isnan(data[0])]
            except ValueError:
                v = np.array([])
            out.append({k: (fn(v) if v.size else np.nan) for k, fn in stats.items()})
    return pd.DataFrame(out)


def river_distance(segs: gpd.GeoDataFrame, cfg: dict) -> pd.Series:
    min_lon, min_lat, max_lon, max_lat = cfg["bbox"]
    rivers = ox.features_from_bbox(bbox=(min_lon, min_lat, max_lon, max_lat),
                                   tags={"waterway": ["river"]})
    rivers = rivers[rivers.geom_type.isin(["LineString", "MultiLineString"])].to_crs(segs.crs)
    rivers.to_file(INTERIM / "rivers.gpkg")
    union = rivers.union_all()
    return segs.geometry.apply(lambda g: g.distance(union))


def main() -> None:
    cfg = load_config()
    crs = cfg["metric_crs"]
    print("Downloading DEM tiles ...")
    tiles = download_tiles(cfg["bbox"])
    dem_path = mosaic_to_utm(tiles, cfg["bbox"], crs, INTERIM / "dem_utm.tif")

    with rasterio.open(dem_path) as ds:
        dem = ds.read(1)
        profile = ds.profile
        res = ds.res[0]
    layers = derive_layers(dem, res)
    for name, arr in layers.items():
        if name != "elev":
            write_layer(arr, profile, INTERIM / f"{name}_utm.tif")

    segs = gpd.read_file(INTERIM / "segments.gpkg", layer="segments")
    zones = segs.buffer(cfg["terrain"]["sample_buffer_m"]).values

    print("Zonal stats per segment ...")
    p90 = lambda v: np.percentile(v, 90)  # noqa: E731
    parts = [
        zonal(dem_path, tqdm(zones, desc="elev"), {
            "elev_mean": np.mean, "elev_min": np.min, "elev_max": np.max}),
        zonal(INTERIM / "slope_utm.tif", zones, {
            "slope_mean": np.mean, "slope_max": np.max, "slope_p90": p90,
            "steep_frac_30": lambda v: float((v > 30).mean())}),
        zonal(INTERIM / "curv_utm.tif", zones, {
            "curv_mean": np.mean, "concave_frac": lambda v: float((v < -0.5).mean())}),
        zonal(INTERIM / "aspect_utm.tif", zones, {
            "aspect_sin": lambda v: float(np.mean(np.sin(np.radians(v)))),
            "aspect_cos": lambda v: float(np.mean(np.cos(np.radians(v))))}),
    ]
    feats = pd.concat([segs[["segment_id"]]] + parts, axis=1)
    feats["relief"] = feats["elev_max"] - feats["elev_min"]

    print("Distance to rivers ...")
    feats["dist_river_m"] = river_distance(segs, cfg).values

    feats.to_parquet(INTERIM / "terrain_features.parquet", index=False)
    print(f"Saved terrain features for {len(feats)} segments")
    print(feats.describe().T[["mean", "min", "max"]].round(2))


if __name__ == "__main__":
    main()
