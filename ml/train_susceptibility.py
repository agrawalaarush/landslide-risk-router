"""Model 1 — Susceptibility: how prone is each ~1 km cell to landslides, from terrain alone?

Label: cell touched by a mapped landslide (GSI + precise NASA).
Validation: spatial block cross-validation (20 km blocks). Plain random CV would put a cell's
neighbours in the training set and make the score look much better than it really is.

Output: backend/artifacts/susceptibility_model.json, data/interim/cells_susc.parquet,
        ml/outputs/susceptibility_metrics.json
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

from _paths import ARTIFACTS, INTERIM, OUTPUTS, load_config
from r01_region_terrain import STATIC_FEATURES

PARAMS = dict(n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.8,
              colsample_bytree=0.8, min_child_weight=5, eval_metric="aucpr", n_jobs=4)


def load_training_table() -> pd.DataFrame:
    cells = pd.read_parquet(INTERIM / "cells.parquet")
    inv = pd.read_parquet(INTERIM / "inventory_cells.parquet", columns=["cell_id"])
    cells["label"] = cells.cell_id.isin(inv.cell_id).astype(int)
    return cells


def spatial_blocks(cells: pd.DataFrame, cell_m: float, block_km: float) -> np.ndarray:
    n = max(1, int(round(block_km * 1000 / cell_m)))
    return (cells.row // n).astype(str).values + "_" + (cells.col // n).astype(str).values


def make_model(y: np.ndarray, seed: int) -> xgb.XGBClassifier:
    pos = max(1, int(y.sum()))
    return xgb.XGBClassifier(**PARAMS, scale_pos_weight=(len(y) - pos) / pos, random_state=seed)


def mean_abs_contrib(model: xgb.XGBClassifier, X: pd.DataFrame) -> dict:
    contrib = model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)[:, :-1]
    imp = np.abs(contrib).mean(axis=0)
    return dict(sorted(zip(X.columns, imp.round(4).tolist()), key=lambda kv: -kv[1]))


def main() -> None:
    cfg = load_config()
    mc = cfg["model"]
    cells = load_training_table()
    X, y = cells[STATIC_FEATURES], cells.label.values
    print(f"{len(cells):,} cells, {y.sum():,} with landslides ({y.mean():.2%})")
    if y.sum() < 20:
        raise SystemExit("Too few landslide cells to train. Add the GSI inventory to data/raw/gsi/.")

    groups = spatial_blocks(cells, cfg["region"]["cell_m"], mc["block_km"])
    oof = np.zeros(len(cells))
    for fold, (tr, te) in enumerate(GroupKFold(n_splits=mc["folds"]).split(X, y, groups)):
        m = make_model(y[tr], mc["random_state"] + fold)
        m.fit(X.iloc[tr], y[tr])
        oof[te] = m.predict_proba(X.iloc[te])[:, 1]

    metrics = {
        "cells": int(len(cells)), "landslide_cells": int(y.sum()), "base_rate": float(y.mean()),
        "cv": f"{mc['folds']}-fold spatial block CV ({mc['block_km']} km blocks)",
        "roc_auc": float(roc_auc_score(y, oof)),
        "pr_auc": float(average_precision_score(y, oof)),
        # the honest comparison: is the model better than "steeper = riskier"?
        "baseline_slope_only_roc_auc": float(roc_auc_score(y, cells.slope_p90.fillna(0))),
        "baseline_slope_only_pr_auc": float(average_precision_score(y, cells.slope_p90.fillna(0))),
    }
    # how much of the landslide area does the riskiest 10% of cells capture?
    top = oof >= np.quantile(oof, 0.9)
    metrics["landslides_in_top10pct_cells"] = float(y[top].sum() / y.sum())

    final = make_model(y, mc["random_state"])
    final.fit(X, y)
    final.save_model(ARTIFACTS / "susceptibility_model.json")
    metrics["feature_importance"] = mean_abs_contrib(final, X)

    out = cells[["cell_id", "row", "col", "lon", "lat"]].copy()
    out["susc_oof"], out["susc"] = oof, final.predict_proba(X)[:, 1]
    out.to_parquet(INTERIM / "cells_susc.parquet", index=False)
    (OUTPUTS / "susceptibility_metrics.json").write_text(json.dumps(metrics, indent=2))

    print(f"Spatial-CV ROC AUC {metrics['roc_auc']:.3f} (slope-only baseline "
          f"{metrics['baseline_slope_only_roc_auc']:.3f}); PR AUC {metrics['pr_auc']:.3f} "
          f"(base rate {metrics['base_rate']:.3f})")
    print(f"Riskiest 10% of cells hold {metrics['landslides_in_top10pct_cells']:.0%} of landslide cells")
    print("Top factors:", list(metrics["feature_importance"])[:5])


if __name__ == "__main__":
    main()
