"""Landslide Risk Router API.

    uvicorn app.main:app --reload        (from backend/)

mode = "live" (last 35 days of rain + 7-day forecast) or a scenario id (historical replay).
"""
from __future__ import annotations

import os
import time
from functools import lru_cache

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware

from . import weather
from .model import LEVEL_ORDER, DayRisk, explain, load, rain_table, score_days
from .routing import build_graph, routes

app = FastAPI(title="Landslide Risk Router API", version="1.0.0",
              description="Per-segment landslide risk for the Rishikesh–Kedarnath road. "
                          "Risk estimates only: always follow official advisories.")
app.add_middleware(CORSMiddleware, allow_origins=os.environ.get("ALLOWED_ORIGINS", "*").split(","),
                   allow_methods=["GET"], allow_headers=["*"])
app.add_middleware(GZipMiddleware, minimum_size=1000)

_scores: dict[str, tuple[float, dict]] = {}


def _art():
    return load()


@lru_cache(maxsize=1)
def _graph():
    return build_graph(_art())


def scored(mode: str) -> dict:
    """{'days': [...], 'risk': {date: DayRisk}, 'today', 'source', 'updated'} for a mode, cached."""
    hit = _scores.get(mode)
    if hit and (mode != "live" or time.time() - hit[0] < weather.TTL_S):
        return hit[1]
    art = _art()
    if mode == "live":
        try:
            w = weather.fetch(art.rain_keys)
        except weather.WeatherUnavailable as e:
            raise HTTPException(503, f"{e}. Try a historical replay instead.") from e
        series, days, today = w["series"], w["days"], w["today"]
        source, updated = "Open-Meteo forecast (ECMWF/GFS blend)", w["fetched_at"]
    elif mode in art.scenarios:
        s = art.scenarios[mode]
        series, days, today = s["series"], s["days"], None
        source, updated = "ERA5 reanalysis (historical)", None
    else:
        raise HTTPException(404, f"unknown mode '{mode}'; use 'live' or one of {list(art.scenarios)}")
    table = rain_table(series)
    risk = {d.date: d for d in score_days(art, table, days)}
    out = {"days": days, "risk": risk, "today": today, "source": source, "updated": updated}
    _scores[mode] = (time.time(), out)
    return out


def _day(mode: str, day: str | None) -> tuple[dict, DayRisk]:
    s = scored(mode)
    d = day or s["today"] or s["days"][0]
    if d not in s["risk"]:
        raise HTTPException(404, f"day {d} not available; choose from {s['days']}")
    return s, s["risk"][d]


@app.get("/api/health")
def health():
    art = _art()
    return {"ok": True, "segments": len(art.seg_ids), "trained_on": art.meta.get("trained_on")}


@app.get("/api/meta")
def meta():
    art = _art()
    return {
        "corridor": art.corridor,
        "levels": art.meta["levels"], "level_order": LEVEL_ORDER,
        "level_percentiles": art.meta.get("level_percentiles"),
        "metrics": art.meta["metrics"], "importance": art.meta.get("importance"),
        "trained_on": art.meta.get("trained_on"), "data": art.meta.get("data"),
        "modes": [{"id": "live", "title": "Live forecast", "blurb": "Last 35 days of rain + 7-day forecast"}]
                 + [{"id": s["id"], "title": s["title"], "blurb": s["blurb"]} for s in art.scenarios.values()],
        "disclaimer": "Risk estimates from a statistical model, not a safety guarantee. "
                      "Always follow official advisories (SDRF, district administration, BRO).",
    }


@app.get("/api/segments")
def segments():
    """Static geometry + terrain info. Fetch once; colour it with /api/risk."""
    return _art().segments


@app.get("/api/susceptibility")
def susceptibility():
    return _art().susc_cells


@app.get("/api/outlook")
def outlook(mode: str = "live"):
    art = _art()
    s = scored(mode)
    days = []
    for d in s["days"]:
        r = s["risk"][d]
        m = art.main_route
        lv = r.level[m]
        worst = int(np.argmax(np.where(m, r.prob, -1)))
        days.append({
            "date": d, "max_level": LEVEL_ORDER[max(LEVEL_ORDER.index(v) for v in lv)] if len(lv) else "low",
            "max_prob": float(r.prob[m].max()) if m.any() else 0.0,
            "high_km": round(float(art.lengths[m][np.isin(lv, ["high", "very_high"])].sum() / 1000), 1),
            "very_high_km": round(float(art.lengths[m][lv == "very_high"].sum() / 1000), 1),
            "mean_rain_3d": round(float(r.X.loc[m, "rain_3d"].mean()), 1),
            "mean_rain_mm": round(float(r.X.loc[m, "rain_mm"].mean()), 1),
            "worst_segment": art.seg_ids[worst],
        })
    future = [x for x in days if not s["today"] or x["date"] >= s["today"]]
    best = min(future, key=lambda x: (LEVEL_ORDER.index(x["max_level"]), x["high_km"], x["max_prob"]))
    return {"mode": mode, "source": s["source"], "updated": s["updated"], "today": s["today"],
            "days": days, "best_day": best["date"]}


@app.get("/api/risk")
def risk(mode: str = "live", day: str | None = None):
    s, r = _day(mode, day)
    return {"mode": mode, "day": r.date, "source": s["source"],
            "segments": [{"id": sid, "p": round(float(p), 5), "level": lv}
                         for sid, p, lv in zip(_art().seg_ids, r.prob, r.level)]}


@app.get("/api/segment/{segment_id}")
def segment(segment_id: str, mode: str = "live", day: str | None = None):
    art = _art()
    if segment_id not in art.index:
        raise HTTPException(404, f"unknown segment {segment_id}")
    i = art.index[segment_id]
    s, r = _day(mode, day)
    props = art.segments["features"][i]["properties"]
    return {
        "segment_id": segment_id, "road_name": props.get("road_name"), "day": r.date, "mode": mode,
        "probability": float(r.prob[i]), "level": r.level[i],
        "susceptibility": props["susceptibility"], "terrain_factors": props.get("terrain_factors", []),
        "rain": {k: round(float(r.X.iloc[i][k]), 1) for k in r.X.columns if k != "susceptibility"},
        "drivers": explain(art, r.X.iloc[[i]]),
        "timeline": [{"date": d, "p": float(s["risk"][d].prob[i]), "level": s["risk"][d].level[i]} for d in s["days"]],
    }


@app.get("/api/route")
def route(mode: str = "live", day: str | None = None,
          origin: str = Query("Rishikesh", alias="from"), dest: str = Query("Gaurikund", alias="to")):
    art = _art()
    wps = {w["name"].lower(): w for w in art.corridor["waypoints"]}
    if origin.lower() not in wps or dest.lower() not in wps:
        raise HTTPException(404, f"from/to must be one of {[w['name'] for w in art.corridor['waypoints']]}")
    s, r = _day(mode, day)
    found = routes(art, _graph(), wps[origin.lower()], wps[dest.lower()], r.prob, r.level)
    if not found:
        raise HTTPException(404, "no road connection between those places in this corridor")
    return {"mode": mode, "day": r.date, "from": origin, "to": dest, "routes": found}
