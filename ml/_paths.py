"""Lets ml/ scripts import the pipeline helpers and the shared backend feature code."""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "pipeline", ROOT / "backend"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from common import INTERIM, PROCESSED, load_config  # noqa: E402,F401

ARTIFACTS = Path(os.environ.get("LRR_ARTIFACTS", ROOT / "backend" / "artifacts"))
OUTPUTS = Path(os.environ.get("LRR_OUTPUTS", ROOT / "ml" / "outputs"))
for _p in (ARTIFACTS, OUTPUTS):
    _p.mkdir(parents=True, exist_ok=True)
