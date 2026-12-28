"""Road graph built from the segments; shortest vs. risk-aware routes."""
from __future__ import annotations

import math

import networkx as nx
import numpy as np

from .model import LEVEL_ORDER, Artifacts

RISK_WEIGHT = {"low": 0.0, "moderate": 1.0, "high": 6.0, "very_high": 25.0}   # extra cost per metre


def _node(xy) -> tuple[float, float]:
    return (round(xy[0], 4), round(xy[1], 4))   # ~10 m snap so touching segments connect


def build_graph(art: Artifacts) -> nx.MultiGraph:
    g = nx.MultiGraph()
    for i, f in enumerate(art.segments["features"]):
        c = f["geometry"]["coordinates"]
        g.add_edge(_node(c[0]), _node(c[-1]), key=i, seg=i, length=art.lengths[i])
    return g


def nearest_node(g: nx.MultiGraph, lat: float, lon: float):
    k = math.cos(math.radians(lat))
    return min(g.nodes, key=lambda n: (n[1] - lat) ** 2 + ((n[0] - lon) * k) ** 2)


def _path_segments(g, nodes, weight) -> list[int]:
    segs = []
    for a, b in zip(nodes[:-1], nodes[1:]):
        best = min(g[a][b].values(), key=lambda e: weight(a, b, {0: e}))
        segs.append(best["seg"])
    return segs


def summarise(art: Artifacts, segs: list[int], prob: np.ndarray, level: np.ndarray, kind: str) -> dict:
    km = np.cumsum([0.0] + [art.lengths[s] / 1000 for s in segs])
    stretches, cur = [], None
    for i, s in enumerate(segs):
        lv = level[s]
        if LEVEL_ORDER.index(lv) >= 2:
            name = art.segments["features"][s]["properties"].get("road_name")
            if cur and cur["level"] == lv and abs(cur["to_km"] - round(km[i], 1)) < 0.05:
                cur["to_km"] = round(km[i + 1], 1)
                cur["last_segment"] = art.seg_ids[s]
            else:
                cur = {"from_km": round(km[i], 1), "to_km": round(km[i + 1], 1), "level": lv,
                       "road_name": name, "first_segment": art.seg_ids[s], "last_segment": art.seg_ids[s]}
                stretches.append(cur)
        else:
            cur = None
    lv_idx = max((LEVEL_ORDER.index(level[s]) for s in segs), default=0)
    km_at = lambda lvls: round(sum(art.lengths[s] for s in segs if level[s] in lvls) / 1000, 1)  # noqa: E731
    return {"kind": kind, "segment_ids": [art.seg_ids[s] for s in segs], "km": round(km[-1], 1),
            "max_level": LEVEL_ORDER[lv_idx], "max_prob": float(max((prob[s] for s in segs), default=0)),
            "high_km": km_at({"high", "very_high"}), "very_high_km": km_at({"very_high"}),
            "risky_stretches": stretches}


def routes(art: Artifacts, g: nx.MultiGraph, origin: dict, dest: dict,
           prob: np.ndarray, level: np.ndarray) -> list[dict]:
    a, b = nearest_node(g, origin["lat"], origin["lon"]), nearest_node(g, dest["lat"], dest["lon"])
    if a == b:
        return []

    def w_len(u, v, d):
        return min(e["length"] for e in d.values())

    def w_safe(u, v, d):
        return min(e["length"] * (1 + RISK_WEIGHT[level[e["seg"]]]) for e in d.values())

    out = []
    try:
        fast = nx.shortest_path(g, a, b, weight=w_len)
    except nx.NetworkXNoPath:
        return []
    out.append(summarise(art, _path_segments(g, fast, w_len), prob, level, "shortest"))
    safe = nx.shortest_path(g, a, b, weight=w_safe)
    safe_segs = _path_segments(g, safe, w_safe)
    if [art.seg_ids[s] for s in safe_segs] != out[0]["segment_ids"]:
        out.append(summarise(art, safe_segs, prob, level, "safest"))
    return out
