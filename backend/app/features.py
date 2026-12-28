"""Rain features shared by training (ml/) and serving (backend/).

One definition, imported by both, so the model always sees features computed the same way.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

WINDOWS = (3, 7, 15, 30)
API_K = 0.9
RAIN_FEATURES = ["rain_mm"] + [f"rain_{w}d" for w in WINDOWS] + ["api_k09"]
TRIGGER_FEATURES = ["susceptibility"] + RAIN_FEATURES


def antecedent_index(x: np.ndarray, k: float = API_K) -> np.ndarray:
    """API_t = rain_t + k * API_{t-1}: a decaying memory of how soaked the ground is."""
    out = np.zeros(len(x), dtype=float)
    acc = 0.0
    for i, v in enumerate(np.nan_to_num(np.asarray(x, dtype=float))):
        acc = v + k * acc
        out[i] = acc
    return out


def add_rain_windows(df: pd.DataFrame, key: str = "point_id") -> pd.DataFrame:
    """df has columns [key, date, rain_mm]; returns it with all RAIN_FEATURES added.

    Windows END on each day (inclusive), so a day's features only use rain up to that day.
    """
    df = df.sort_values([key, "date"]).copy()
    df["rain_mm"] = df["rain_mm"].astype(float).fillna(0.0)
    g = df.groupby(key, sort=False)["rain_mm"]
    for w in WINDOWS:
        df[f"rain_{w}d"] = g.transform(lambda s, w=w: s.rolling(w, min_periods=1).sum())
    df["api_k09"] = g.transform(lambda s: pd.Series(antecedent_index(s.to_numpy()), index=s.index))
    return df
