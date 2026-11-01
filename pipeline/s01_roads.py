"""Step 1 — Fetch the corridor road network from OpenStreetMap and cut it into segments.

Output: data/interim/segments.gpkg  (one row per ~500 m road segment)
"""
from __future__ import annotations

import geopandas as gpd
import networkx as nx
import numpy as np
import osmnx as ox
from shapely.geometry import LineString, MultiLineString
from shapely.ops import linemerge, substring, unary_union

from common import INTERIM, RAW, load_config


def fetch_graph(cfg: dict) -> nx.MultiDiGraph:
    min_lon, min_lat, max_lon, max_lat = cfg["bbox"]
    types = "|".join(cfg["roads"]["highway_types"])
    print(f"Downloading OSM roads ({types}) for bbox {cfg['bbox']} ...")
    g = ox.graph_from_bbox(
        bbox=(min_lon, min_lat, max_lon, max_lat),
        custom_filter=f'["highway"~"{types}"]',
        simplify=True,
        retain_all=False,
    )
    ox.save_graphml(g, RAW / "osm_roads.graphml")
    return g


def main_route(g: nx.MultiDiGraph, cfg: dict) -> LineString:
    """Shortest path through the waypoints = the corridor's main road."""
    wps = cfg["waypoints"]
    nodes = [ox.distance.nearest_nodes(g, w["lon"], w["lat"]) for w in wps]
    path: list[int] = []
    for a, b in zip(nodes[:-1], nodes[1:]):
        leg = nx.shortest_path(g, a, b, weight="length")
        path += leg if not path else leg[1:]
    edges = ox.routing.route_to_gdf(g, path)
    merged = linemerge(unary_union(edges.geometry.values))
    if isinstance(merged, MultiLineString):  # gaps -> keep pieces in order
        merged = LineString([pt for part in merged.geoms for pt in part.coords])
    return merged


def segment_lines(lines: gpd.GeoDataFrame, seg_len: float) -> gpd.GeoDataFrame:
    rows = []
    for idx, row in lines.iterrows():
        geom = row.geometry
        n = max(1, int(np.ceil(geom.length / seg_len)))
        for i in range(n):
            part = substring(geom, i * seg_len, min((i + 1) * seg_len, geom.length))
            if part.length < 1:
                continue
            rows.append({
                "road_id": idx,
                "road_name": row.get("name"),
                "highway": row.get("highway"),
                "seg_index": i,
                "geometry": part,
            })
    segs = gpd.GeoDataFrame(rows, crs=lines.crs)
    segs["length_m"] = segs.length
    segs.insert(0, "segment_id", [f"S{i:05d}" for i in range(len(segs))])
    return segs


def main() -> None:
    cfg = load_config()
    crs = cfg["metric_crs"]
    g = fetch_graph(cfg)

    route = gpd.GeoSeries([main_route(g, cfg)], crs="EPSG:4326").to_crs(crs)
    route.to_file(INTERIM / "main_route.gpkg")
    corridor = route.buffer(cfg["roads"]["corridor_buffer_m"]).iloc[0]

    edges = ox.graph_to_gdfs(g, nodes=False).to_crs(crs)
    edges = edges[edges.intersects(corridor)].copy()
    # undirected: drop the reverse duplicate of two-way roads
    edges["key2"] = edges.geometry.apply(lambda ge: tuple(sorted([ge.coords[0], ge.coords[-1]])))
    edges = edges.drop_duplicates("key2").drop(columns="key2").reset_index(drop=True)
    for col in ("name", "highway"):
        edges[col] = edges[col].apply(lambda v: v[0] if isinstance(v, list) else v)

    segs = segment_lines(edges[["name", "highway", "geometry"]], cfg["roads"]["segment_length_m"])
    segs["on_main_route"] = segs.intersects(route.buffer(30).iloc[0])
    segs.to_file(INTERIM / "segments.gpkg", layer="segments")
    print(f"Saved {len(segs)} segments "
          f"({segs.on_main_route.sum()} on main route, {segs.length_m.sum() / 1000:.1f} km total)")


if __name__ == "__main__":
    main()
