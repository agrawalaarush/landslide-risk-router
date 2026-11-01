"""Step 5 — Sanity-check map: segments coloured by max slope + landslide events.

Open data/processed/week1_map.html in a browser. If events don't sit on/near
the road, or slopes look wrong, fix it now before training anything.
"""
from __future__ import annotations

import folium
import geopandas as gpd
import pandas as pd
from branca.colormap import linear

from common import INTERIM, PROCESSED


def main() -> None:
    segs = gpd.read_file(INTERIM / "segments.gpkg", layer="segments").to_crs("EPSG:4326")
    feats = pd.read_parquet(INTERIM / "terrain_features.parquet")
    segs = segs.merge(feats[["segment_id", "slope_p90", "dist_river_m"]], on="segment_id", how="left")
    events = gpd.read_file(INTERIM / "landslides.gpkg", layer="events").to_crs("EPSG:4326")

    c = segs.union_all().centroid
    m = folium.Map(location=[c.y, c.x], zoom_start=10, tiles="OpenTopoMap")
    cmap = linear.YlOrRd_09.scale(segs.slope_p90.min(), segs.slope_p90.max())
    cmap.caption = "Segment slope (p90, degrees)"

    for _, r in segs.iterrows():
        folium.PolyLine(
            [(y, x) for x, y in r.geometry.coords],
            color=cmap(r.slope_p90) if pd.notna(r.slope_p90) else "#888",
            weight=5, opacity=0.9,
            tooltip=f"{r.segment_id} | slope p90 {r.slope_p90:.0f}° | river {r.dist_river_m:.0f} m",
        ).add_to(m)

    for _, e in events.iterrows():
        folium.CircleMarker(
            (e.geometry.y, e.geometry.x), radius=4, color="#1f3a93", fill=True, fill_opacity=0.8,
            tooltip=f"{e.event_id} | {str(e.date)[:10]} | {e.source}",
        ).add_to(m)

    cmap.add_to(m)
    out = PROCESSED / "week1_map.html"
    m.save(out)
    print(f"Map saved: {out}")


if __name__ == "__main__":
    main()
