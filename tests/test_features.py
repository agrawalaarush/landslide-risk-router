"""Unit tests for the rain features shared by training and serving (no network, no artifacts)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.features import RAIN_FEATURES, add_rain_windows, antecedent_index  # noqa: E402


def _rain(values, point="a"):
    return pd.DataFrame({"point_id": point, "date": pd.date_range("2026-07-01", periods=len(values)),
                         "rain_mm": values})


def test_antecedent_index_decays_after_rain_stops():
    assert antecedent_index(np.array([10.0, 0.0, 0.0]), k=0.5) == pytest.approx([10.0, 5.0, 2.5])


def test_missing_rain_counts_as_dry():
    assert antecedent_index(np.array([10.0, np.nan]), k=0.5) == pytest.approx([10.0, 5.0])
    assert add_rain_windows(_rain([4.0, None, 6.0]))["rain_3d"].tolist() == [4.0, 4.0, 10.0]


def test_windows_include_the_day_itself_and_drop_old_rain():
    out = add_rain_windows(_rain([1.0, 2.0, 3.0, 4.0]))
    assert out["rain_3d"].tolist() == [1.0, 3.0, 6.0, 9.0]


def test_features_never_use_future_rain():
    calm = add_rain_windows(_rain([5.0] * 10 + [0.0] * 5))
    storm = add_rain_windows(_rain([5.0] * 10 + [300.0] * 5))
    pd.testing.assert_frame_equal(calm[RAIN_FEATURES].iloc[:10], storm[RAIN_FEATURES].iloc[:10])


def test_points_do_not_leak_into_each_other():
    both = pd.concat([_rain([100.0] * 5, "wet"), _rain([0.0] * 5, "dry")]).sample(frac=1, random_state=0)
    out = add_rain_windows(both)
    assert (out.loc[out["point_id"] == "dry", RAIN_FEATURES] == 0).all().all()
