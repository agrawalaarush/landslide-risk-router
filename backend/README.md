# backend/ — FastAPI

```bash
cd backend && pip install -r requirements.txt
uvicorn app.main:app --reload          # http://localhost:8000/docs
```

| Endpoint | What |
|---|---|
| `GET /api/meta` | corridor, model metrics, risk levels, available modes |
| `GET /api/segments` | road geometry + terrain susceptibility (fetch once) |
| `GET /api/outlook?mode=` | per-day worst level, high-risk km, best day to travel |
| `GET /api/risk?mode=&day=` | level of every segment on a day |
| `GET /api/segment/{id}?mode=&day=` | why: rain and terrain drivers, timeline |
| `GET /api/route?from=&to=&mode=&day=` | main road vs. lower-risk route, risky stretches by km |

`mode` = `live` (Open-Meteo: last 35 days + 7-day forecast, cached 3 h) or a replay id (`kedarnath_2013`, ...).
`artifacts/` is produced by `pipeline/run_week2.py` and committed so the API deploys without the training data.
