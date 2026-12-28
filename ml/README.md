# ml/ — the two models

| Model | Question | Trained on | Validated with |
|---|---|---|---|
| `train_susceptibility.py` | Which ~1 km cells are prone to landslides? (terrain only) | Every cell in Garhwal; label = touched by a GSI-mapped or precise NASA landslide | 5-fold **spatial block** CV (20 km blocks), vs. a slope-only baseline |
| `train_trigger.py` | Given that terrain, how likely is a slide **today**? | Dated landslides vs. three kinds of "no landslide" samples | **Temporal** split (train < 2016, test ≥ 2016), vs. rain-only and terrain-only baselines |

Risk = trigger model(susceptibility of the segment's worst cell, rain features of its nearest rain point).
Levels are percentiles of *ordinary monsoon days*: moderate > 90%, high > 98%, very high > 99.5%.

Design choices worth defending in an interview:
- **Region, not road.** Only 17 slides sit within 500 m of the road; Garhwal has thousands mapped.
- **Spatial CV.** Random CV leaks neighbouring cells into the test set and inflates the score.
- **Monotone constraints.** More rain can never lower the risk; the model can't learn nonsense from noisy labels.
- **Three negative types.** Same place/other day teaches rain; other place/same day teaches terrain.
- **Always compare to a baseline.** If the model can't beat "steeper is riskier" or "more rain is riskier", say so.

Outputs: `ml/outputs/*_metrics.json`, `backend/artifacts/`.
