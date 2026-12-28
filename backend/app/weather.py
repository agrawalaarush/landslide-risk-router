"""Live rain: the last 35 days (so 30-day windows are complete) + 7-day forecast, from Open-Meteo.

One request covers every rain point on the road. Cached for 3 hours; the free API is plenty.
"""
from __future__ import annotations

import time
from datetime import datetime, timezone

import httpx

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
TTL_S = 3 * 3600
_cache: dict = {}


class WeatherUnavailable(RuntimeError):
    pass


def fetch(keys: list[str]) -> dict:
    """{key: {dates, rain_mm}}, plus 'today' and 'fetched_at'."""
    keys = sorted(set(keys))
    hit = _cache.get("live")
    if hit and hit["keys"] == keys and time.time() - hit["t"] < TTL_S:
        return hit["data"]
    lats = ",".join(k.split(",")[0] for k in keys)
    lons = ",".join(k.split(",")[1] for k in keys)
    params = {"latitude": lats, "longitude": lons, "daily": "precipitation_sum",
              "past_days": 35, "forecast_days": 7, "timezone": "Asia/Kolkata"}
    try:
        r = httpx.get(FORECAST_URL, params=params, timeout=30)
        r.raise_for_status()
        js = r.json()
    except (httpx.HTTPError, ValueError) as e:
        if hit:   # stale beats nothing
            return hit["data"]
        raise WeatherUnavailable(f"Open-Meteo forecast unavailable: {e}") from e
    js = js if isinstance(js, list) else [js]
    series = {k: {"dates": j["daily"]["time"],
                  "rain_mm": [v if v is not None else 0.0 for v in j["daily"]["precipitation_sum"]]}
              for k, j in zip(keys, js)}
    dates = js[0]["daily"]["time"]
    data = {"series": series, "days": dates[-7:], "today": dates[-7],
            "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    _cache["live"] = {"keys": keys, "t": time.time(), "data": data}
    return data
