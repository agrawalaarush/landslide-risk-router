"""Run the whole Week 1 data pipeline in order.

    cd pipeline && python run_week1.py            # all steps
    cd pipeline && python run_week1.py 3 4        # only steps 3 and 4
"""
import sys

import s01_roads
import s02_terrain
import s03_landslides
import s04_rainfall
import s05_sanity_map

STEPS = {
    1: ("Roads + segments", s01_roads.main),
    2: ("Terrain features", s02_terrain.main),
    3: ("Landslide events", s03_landslides.main),
    4: ("Rainfall history", s04_rainfall.main),
    5: ("Sanity map", s05_sanity_map.main),
}

if __name__ == "__main__":
    wanted = [int(a) for a in sys.argv[1:]] or list(STEPS)
    for n in wanted:
        name, fn = STEPS[n]
        print(f"\n=== Step {n}: {name} ===")
        fn()
    print("\nDone. Open data/processed/week1_map.html to eyeball the results.")
