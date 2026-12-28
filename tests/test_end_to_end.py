"""End-to-end test on a synthetic world (no network): labels -> both models -> artifacts -> API.

    pip install pytest && pytest -q tests
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def world(tmp_path_factory):
    base = tmp_path_factory.mktemp("synth")
    env = {**os.environ, "LRR_DATA": str(base / "data"), "LRR_ARTIFACTS": str(base / "artifacts"),
           "LRR_OUTPUTS": str(base / "outputs")}
    run = lambda *a, cwd=ROOT: subprocess.run([sys.executable, *a], cwd=cwd, env=env, check=True,  # noqa: E731
                                              capture_output=True, text=True)
    run("tests/synthetic.py")
    run("run_week2.py", "2", "4", "5", "6", cwd=ROOT / "pipeline")
    os.environ.update({k: env[k] for k in ("LRR_ARTIFACTS",)})
    sys.path.insert(0, str(ROOT / "backend"))
    return base


def test_models_learn_the_planted_rules(world):
    susc = json.loads((world / "outputs" / "susceptibility_metrics.json").read_text())
    trig = json.loads((world / "outputs" / "trigger_metrics.json").read_text())
    assert susc["roc_auc"] > 0.6
    assert list(susc["feature_importance"])[0] in {"slope_p90", "steep_frac_30", "slope_mean", "relief"}
    assert trig["roc_auc"] > 0.8
    assert trig["baseline_rain_3d_only_roc_auc"] > trig["baseline_susceptibility_only_roc_auc"]


def test_api_replays_the_2013_storm(world):
    from fastapi.testclient import TestClient
    from app.main import app

    c = TestClient(app)
    assert c.get("/api/health").json()["ok"]
    days = {d["date"]: d for d in c.get("/api/outlook", params={"mode": "kedarnath_2013"}).json()["days"]}
    assert days["2013-06-12"]["max_level"] == "low"
    assert days["2013-06-17"]["max_level"] == "very_high"

    risk = c.get("/api/risk", params={"mode": "kedarnath_2013", "day": "2013-06-17"}).json()
    sid = risk["segments"][0]["id"]
    seg = c.get(f"/api/segment/{sid}", params={"mode": "kedarnath_2013", "day": "2013-06-17"}).json()
    assert seg["drivers"][0]["feature"].startswith(("rain", "api"))
    assert len(seg["timeline"]) == len(days)

    rt = c.get("/api/route", params={"mode": "kedarnath_2013", "day": "2013-06-17",
                                     "from": "Rishikesh", "to": "Gaurikund"}).json()
    assert rt["routes"][0]["km"] > 50 and rt["routes"][0]["max_level"] == "very_high"
    assert c.get("/api/risk", params={"mode": "nope"}).status_code == 404
