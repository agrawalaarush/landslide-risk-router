"""Weeks 2–3: regional training data, both models, and the API artifacts.

    cd pipeline
    python run_week2.py            # everything (first run: ~30–60 min, mostly downloads)
    python run_week2.py 4 5 6      # only retrain + re-export (seconds)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ml"))

import r01_region_terrain  # noqa: E402
import r02_labels  # noqa: E402
import r03_region_rain  # noqa: E402
import export_artifacts  # noqa: E402
import train_susceptibility  # noqa: E402
import train_trigger  # noqa: E402

STEPS = {
    1: ("Region terrain (1 km cells)", r01_region_terrain.main),
    2: ("Landslide labels (GSI + NASA)", r02_labels.main),
    3: ("Region rainfall history", r03_region_rain.main),
    4: ("Model 1: terrain susceptibility", train_susceptibility.main),
    5: ("Model 2: rain trigger", train_trigger.main),
    6: ("Export artifacts for the API", export_artifacts.main),
}

if __name__ == "__main__":
    wanted = [int(a) for a in sys.argv[1:]] or list(STEPS)
    for n in wanted:
        name, fn = STEPS[n]
        print(f"\n=== Step {n}: {name} ===")
        fn()
    print("\nDone. Metrics: ml/outputs/*.json   API files: backend/artifacts/")
