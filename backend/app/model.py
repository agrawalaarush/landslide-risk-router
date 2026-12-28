"""Loads the trained artifacts and turns rain series into per-segment risk."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from .features import RAIN_FEATURES, TRIGGER_FEATURES, add_rain_windows

ARTIFACTS = Path(os.environ.get("LRR_ARTIFACTS", Path(__file__).resolve().parents[1] / "artifacts"))
LEVEL_ORDER = ["low", "moderate", "high", "very_high"]
RAIN_LABELS = {
    "rain_mm": "rain that day", "rain_3d": "rain over 3 days", "rain_7d": "rain over 7 days",
    "rain_15d": "rain over 15 days", "rain_30d": "rain over 30 days", "api_k09": "how soaked the ground is",
    "susceptibility": "terrain (slope, relief, rivers)",
}


@dataclass
class Artifacts:
    segments: dict
    meta: dict
    corridor: dict
    susc_cells: dict
    scenarios: dict[str, dict]
    booster: xgb.Booster
    seg_ids: list[str] = field(init=False)
    susc: np.ndarray = field(init=False)
    rain_keys: list[str] = field(init=False)
    lengths: np.ndarray = field(init=False)
    main_route: np.ndarray = field(init=False)
    index: dict[str, int] = field(init=False)

    def __post_init__(self):
        props = [f["properties"] for f in self.segments["features"]]
        self.seg_ids = [p["segment_id"] for p in props]
        self.susc = np.array([p["susceptibility"] for p in props], dtype=float)
        self.rain_keys = [p["rain_key"] for p in props]
        self.lengths = np.array([p["length_m"] for p in props], dtype=float)
        self.main_route = np.array([bool(p.get("on_main_route")) for p in props])
        self.index = {sid: i for i, sid in enumerate(self.seg_ids)}

    def level(self, p: np.ndarray) -> np.ndarray:
        t = self.meta["levels"]
        out = np.full(len(p), "low", dtype=object)
        for name in ("moderate", "high", "very_high"):
            out[p >= t[name]] = name
        return out


@lru_cache(maxsize=1)
def load(path: Path = ARTIFACTS) -> Artifacts:
    booster = xgb.Booster()
    booster.load_model(path / "trigger_model.json")
    scen = {}
    for p in sorted((path / "scenarios").glob("*.json")):
        s = json.loads(p.read_text())
        scen[s["id"]] = s
    return Artifacts(
        segments=json.loads((path / "segments.geojson").read_text()),
        meta=json.loads((path / "model_meta.json").read_text()),
        corridor=json.loads((path / "corridor.json").read_text()),
        susc_cells=json.loads((path / "susc_cells.json").read_text()),
        scenarios=scen, booster=booster)


def rain_table(series: dict[str, dict]) -> pd.DataFrame:
    """{key: {dates, rain_mm}} -> one row per (key, date) with every rain feature."""
    frames = [pd.DataFrame({"key": k, "date": pd.to_datetime(v["dates"]), "rain_mm": v["rain_mm"]})
              for k, v in series.items()]
    df = add_rain_windows(pd.concat(frames, ignore_index=True), key="key")
    return df.set_index(["key", "date"]).sort_index()


@dataclass
class DayRisk:
    date: str
    prob: np.ndarray
    level: np.ndarray
    X: pd.DataFrame


def score_days(art: Artifacts, table: pd.DataFrame, days: list[str]) -> list[DayRisk]:
    out = []
    for d in days:
        ts = pd.Timestamp(d)
        idx = pd.MultiIndex.from_arrays([art.rain_keys, [ts] * len(art.rain_keys)])
        rain = table.reindex(idx)[RAIN_FEATURES].fillna(0.0).reset_index(drop=True)
        X = pd.concat([pd.DataFrame({"susceptibility": art.susc}), rain], axis=1)[TRIGGER_FEATURES]
        p = art.booster.predict(xgb.DMatrix(X))
        out.append(DayRisk(d, p, art.level(p), X))
    return out


def explain(art: Artifacts, X_row: pd.DataFrame) -> list[dict]:
    """Per-feature push towards (+) or away from (-) a landslide, in log-odds."""
    c = art.booster.predict(xgb.DMatrix(X_row), pred_contribs=True)[0][:-1]
    rows = [{"feature": f, "label": RAIN_LABELS.get(f, f), "value": round(float(X_row.iloc[0][f]), 3),
             "effect": round(float(v), 3)} for f, v in zip(TRIGGER_FEATURES, c)]
    return sorted(rows, key=lambda r: -abs(r["effect"]))
