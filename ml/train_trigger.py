"""Model 2 — Rain trigger: given how prone a place is (Model 1) and the recent rain,
how likely is a landslide there TODAY?

This two-stage design (terrain susceptibility x rainfall trigger) is how operational systems
such as NASA's LHASA work. It needs only DATED events, of which we have far fewer.

Samples:
  positive  = (place, day) of a real dated landslide
  negatives = three kinds per event, so the model must use BOTH inputs:
     same place, other day   -> forces it to learn what the rain does
     other place, same day   -> forces it to learn what the terrain does
     other place, other day  -> the everyday background (also used to set risk levels)
Monotone constraints: risk can only go up with more rain or higher susceptibility.

Output: backend/artifacts/trigger_model.json, backend/artifacts/model_meta.json
"""
from __future__ import annotations

import json
from datetime import date

import numpy as np
import pandas as pd
import xgboost as xgb
from pyproj import Transformer
from scipy.spatial import cKDTree
from sklearn.metrics import average_precision_score, roc_auc_score

from _paths import ARTIFACTS, INTERIM, OUTPUTS, load_config
from app.features import RAIN_FEATURES, TRIGGER_FEATURES
from r03_region_rain import nearest_point

PARAMS = dict(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
              colsample_bytree=0.9, min_child_weight=3, eval_metric="aucpr", n_jobs=4)
# levels = percentiles of ORDINARY MONSOON days (Jun–Sep, random place): "high" means riskier
# than 98% of normal monsoon days. Comparing with all days would flag every drizzle.
LEVELS = {"moderate": 90.0, "high": 98.0, "very_high": 99.5}
MONSOON = (6, 7, 8, 9)


def neighbourhood_susc(tree: cKDTree, susc: np.ndarray, x, y, radius_m) -> np.ndarray:
    """Max susceptibility within each sample's location uncertainty (the slide was somewhere in there)."""
    out = np.empty(len(x))
    for i, (xi, yi, r) in enumerate(zip(x, y, radius_m)):
        idx = tree.query_ball_point((xi, yi), r)
        out[i] = susc[idx].max() if idx else susc[tree.query((xi, yi))[1]]
    return out


def build_samples(cfg: dict, rng: np.random.Generator) -> pd.DataFrame:
    crs, rr, n_neg = cfg["metric_crs"], cfg["region_rain"], cfg["model"]["neg_per_event"]
    cells = pd.read_parquet(INTERIM / "cells.parquet", columns=["cell_id", "x", "y", "lon", "lat"])
    cells = cells.merge(pd.read_parquet(INTERIM / "cells_susc.parquet", columns=["cell_id", "susc_oof"]))
    ev = pd.read_parquet(INTERIM / "dated_events.parquet")
    lo = pd.Timestamp(rr["start_date"]) + pd.Timedelta(days=30)
    hi = pd.Timestamp(rr["end_date"])
    ev = ev[ev.date.between(lo, hi)].reset_index(drop=True)
    if len(ev) < 15:
        raise SystemExit(f"Only {len(ev)} dated events in the rain period; need at least 15.")

    to_m = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    ex, ey = to_m.transform(ev.lon.values, ev.lat.values)
    radius = np.clip(ev.acc_km.values, 0.5, 10) * 1000
    days = (hi - lo).days

    def rand_dates(n, avoid=None):
        d = lo + pd.to_timedelta(rng.integers(0, days, n), unit="D")
        if avoid is not None:   # keep "other day" at least a month away from the real event
            bad = np.abs((d - avoid).days) < 30
            d = d.where(~bad, d + pd.Timedelta(days=60))
            d = d.where(d <= hi, d - pd.Timedelta(days=120))
        return d

    parts = [pd.DataFrame({"kind": "event", "label": 1, "date": ev.date, "x": ex, "y": ey,
                           "lon": ev.lon, "lat": ev.lat, "radius": radius, "event_id": ev.event_id})]
    k = max(1, n_neg // 3)
    rep = np.repeat(np.arange(len(ev)), k)
    pick = lambda n: cells.iloc[rng.integers(0, len(cells), n)]  # noqa: E731
    same_place = pd.DataFrame({"kind": "same_place", "label": 0, "date": rand_dates(len(rep), ev.date.values[rep]),
                               "x": ex[rep], "y": ey[rep], "lon": ev.lon.values[rep],
                               "lat": ev.lat.values[rep], "radius": radius[rep], "event_id": ev.event_id.values[rep]})
    c1, c2 = pick(len(rep)), pick(len(rep))
    same_day = pd.DataFrame({"kind": "same_day", "label": 0, "date": ev.date.values[rep], "x": c1.x.values,
                             "y": c1.y.values, "lon": c1.lon.values, "lat": c1.lat.values,
                             "radius": radius[rep], "event_id": ev.event_id.values[rep]})
    background = pd.DataFrame({"kind": "background", "label": 0, "date": rand_dates(len(rep)),
                               "x": c2.x.values, "y": c2.y.values, "lon": c2.lon.values, "lat": c2.lat.values,
                               "radius": radius[rep], "event_id": ev.event_id.values[rep]})
    s = pd.concat([parts[0], same_place, same_day, background], ignore_index=True)
    s["date"] = pd.to_datetime(s.date).dt.normalize()

    tree = cKDTree(cells[["x", "y"]].values)
    s["susceptibility"] = neighbourhood_susc(tree, cells.susc_oof.values, s.x.values, s.y.values, s.radius.values)

    pts = pd.read_parquet(INTERIM / "region_rain_points.parquet")
    s["point_id"] = nearest_point(pts, s.lat.values, s.lon.values)
    rain = pd.read_parquet(INTERIM / "region_rain.parquet", columns=["point_id", "date"] + RAIN_FEATURES)
    s = s.merge(rain, on=["point_id", "date"], how="left")
    missing = s[RAIN_FEATURES].isna().any(axis=1)
    if missing.any():
        print(f"  dropping {missing.sum()} samples with no rain data")
        s = s[~missing]
    return s.reset_index(drop=True)


def make_model(seed: int) -> xgb.XGBClassifier:
    return xgb.XGBClassifier(**PARAMS, random_state=seed,
                             monotone_constraints="(" + ",".join(["1"] * len(TRIGGER_FEATURES)) + ")")


def evaluate(s: pd.DataFrame, cfg: dict) -> dict:
    test_year = cfg["model"]["test_from_year"]
    is_test = s.date.dt.year >= test_year
    n_tr, n_te = int(s.label[~is_test].sum()), int(s.label[is_test].sum())
    if n_tr >= 15 and n_te >= 10:
        splits, how = [(~is_test, is_test)], f"temporal: train < {test_year}, test >= {test_year}"
    else:   # too few events on one side: leave-years-out instead
        years = s.date.dt.year
        ys = sorted(years.unique())
        folds = np.array_split(ys, min(5, len(ys)))
        splits = [(~years.isin(f), years.isin(f)) for f in folds]
        how = f"leave-years-out ({len(splits)} folds); too few events for a {test_year} split"
    pred = pd.Series(np.nan, index=s.index)
    for tr, te in splits:
        m = make_model(cfg["model"]["random_state"])
        m.fit(s.loc[tr, TRIGGER_FEATURES], s.label[tr])
        pred[te] = m.predict_proba(s.loc[te, TRIGGER_FEATURES])[:, 1]
    ok = pred.notna()
    y, p = s.label[ok], pred[ok]
    res = {"validation": how, "test_events": int(y.sum()), "test_samples": int(ok.sum()),
           "roc_auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p)),
           "base_rate": float(y.mean())}
    for name, col in [("rain_3d_only", "rain_3d"), ("susceptibility_only", "susceptibility")]:
        res[f"baseline_{name}_roc_auc"] = float(roc_auc_score(y, s.loc[ok, col]))
    # the questions a user actually cares about
    for kind in ("same_place", "same_day"):
        sub = ok & s.kind.isin(["event", kind])
        res[f"roc_auc_vs_{kind}"] = float(roc_auc_score(s.label[sub], pred[sub]))
    return res


def main() -> None:
    cfg = load_config()
    rng = np.random.default_rng(cfg["model"]["random_state"])
    s = build_samples(cfg, rng)
    print(f"{int(s.label.sum())} dated landslides, {int((1 - s.label).sum())} comparison samples")
    metrics = evaluate(s, cfg)

    final = make_model(cfg["model"]["random_state"])
    final.fit(s[TRIGGER_FEATURES], s.label)
    final.save_model(ARTIFACTS / "trigger_model.json")

    p = final.predict_proba(s[TRIGGER_FEATURES])[:, 1]
    bg = (s.kind.values == "background") & s.date.dt.month.isin(MONSOON).values
    background = p[bg]
    print(f"  risk levels from {bg.sum()} ordinary monsoon (place, day) samples")
    thresholds = {lvl: float(np.percentile(background, q)) for lvl, q in LEVELS.items()}
    ev_p = p[s.label.values == 1]
    metrics["events_flagged"] = {lvl: float((ev_p >= t).mean()) for lvl, t in thresholds.items()}

    contrib = final.get_booster().predict(xgb.DMatrix(s[TRIGGER_FEATURES]), pred_contribs=True)[:, :-1]
    metrics["feature_importance"] = dict(sorted(
        zip(TRIGGER_FEATURES, np.abs(contrib).mean(0).round(4).tolist()), key=lambda kv: -kv[1]))
    (OUTPUTS / "trigger_metrics.json").write_text(json.dumps(metrics, indent=2))
    s.to_parquet(INTERIM / "trigger_samples.parquet", index=False)

    susc_metrics = json.loads((OUTPUTS / "susceptibility_metrics.json").read_text())
    meta = {
        "trained_on": date.today().isoformat(),
        "features": TRIGGER_FEATURES,
        "levels": thresholds,
        "level_percentiles": LEVELS, "level_reference": "random place, random monsoon day (Jun–Sep)",
        "metrics": {"susceptibility": {k: v for k, v in susc_metrics.items() if k != "feature_importance"},
                    "trigger": {k: v for k, v in metrics.items() if k != "feature_importance"}},
        "importance": {"susceptibility": susc_metrics.get("feature_importance", {}),
                       "trigger": metrics["feature_importance"]},
        "data": {"dated_events": int(s.label.sum()),
                 "rain_period": [cfg["region_rain"]["start_date"], cfg["region_rain"]["end_date"]]},
    }
    (ARTIFACTS / "model_meta.json").write_text(json.dumps(meta, indent=2))

    print(f"Validation ({metrics['validation']}): ROC AUC {metrics['roc_auc']:.3f}, PR AUC {metrics['pr_auc']:.3f}")
    print(f"  baselines: rain-only {metrics['baseline_rain_3d_only_roc_auc']:.3f}, "
          f"terrain-only {metrics['baseline_susceptibility_only_roc_auc']:.3f}")
    print(f"  vs same place other day {metrics['roc_auc_vs_same_place']:.3f} | "
          f"vs other place same day {metrics['roc_auc_vs_same_day']:.3f}")
    print("Real landslides flagged:", {k: f"{v:.0%}" for k, v in metrics["events_flagged"].items()})


if __name__ == "__main__":
    main()
