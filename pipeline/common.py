"""Shared helpers: config loading, paths, small utilities."""
from __future__ import annotations

import os
import time
from pathlib import Path

import requests
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config" / "corridor.yaml"

# LRR_DATA lets tests run the pipeline on synthetic data without touching your real data/
DATA = Path(os.environ.get("LRR_DATA", ROOT / "data"))
RAW = DATA / "raw"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"

for _p in (RAW, INTERIM, PROCESSED):
    _p.mkdir(parents=True, exist_ok=True)

# OSMnx: print progress (so long waits don't look frozen) and cache responses on disk,
# so a re-run after Ctrl+C / a crash doesn't re-download everything.
try:
    import osmnx as ox
    ox.settings.log_console = True
    ox.settings.use_cache = True
    ox.settings.cache_folder = str(RAW / "osm_cache")
    ox.settings.requests_timeout = 180   # a hung server fails in 3 min, not 5
    ox.settings.max_query_area_size = 5e9  # main-roads-only query is light; keep it to 1 request
except ImportError:  # pragma: no cover
    pass


def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_with_retry(url: str, params: dict | None = None, retries: int = 4,
                   timeout: int = 120, stream: bool = False) -> requests.Response:
    """GET with simple exponential backoff (handles 429 / flaky APIs)."""
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, timeout=timeout, stream=stream)
            if r.status_code == 429:
                wait = 2 ** attempt * 5
                print(f"  rate limited, waiting {wait}s ...")
                time.sleep(wait)
                continue
            r.raise_for_status()
            return r
        except requests.RequestException as e:  # noqa: PERF203
            last_err = e
            time.sleep(2 ** attempt)
    raise RuntimeError(f"GET failed after {retries} tries: {url}") from last_err


def find_col(columns, *candidates: str) -> str | None:
    """Return the first column whose lowercase name matches any candidate."""
    lower = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand.lower() in lower:
            return lower[cand.lower()]
    return None
