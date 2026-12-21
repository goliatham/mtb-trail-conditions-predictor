"""Soil model: a small logistic model on soil at the slot hour plus freeze inputs.

It gives the headline (primary) score on the site. NBM and Ensemble are shown
next to it in the model popup. When it has no score for a day, predict.py uses
NBM (then Ensemble) for that day (see SCORE_ORDER in predict.py).

Inputs (see SOIL_FEATURE_COLUMNS):
- Soil moisture and soil temperature at the slot hour, from ecmwf_ifs025
  hourly soil. Soil is the shared exception in CLAUDE.md; no other
  ecmwf_ifs025 value is used.
- Air temperature at the slot and freeze inputs from the NBM hourly air
  temperature (ncep_nbm_conus), so the model follows the NBM data path.

The main models use soil from 00:00 of the day before (31-43 h old at the
slot). The offline test on 2026-12-20 found soil at the slot hour much closer
to rider votes (correlation -0.69 against -0.40).
"""

import json
from datetime import date, timedelta
from pathlib import Path

from weather import LAT, LON, _get

SOIL_HOURLY_CACHE = Path(__file__).parent.parent / "data" / "soil_hourly_ifs.json"
SOIL_MODEL_PATH = Path(__file__).parent.parent / "model" / "model_soil.joblib"

_API_VARS = {
    "soil_moisture_0_to_1cm": "sm_0_1",
    "soil_moisture_1_to_3cm": "sm_1_3",
    "soil_moisture_3_to_9cm": "sm_3_9",
    "soil_temperature_0cm": "st_0",
    "soil_temperature_6cm": "st_6",
}

SOIL_FEATURE_COLUMNS = [
    "slot_soil_moisture_0_1cm",
    "slot_soil_moisture_0_9cm",
    "slot_soil_temp_0cm",
    "slot_soil_temp_6cm",
    "temp_at_slot_c",
    "frozen_hours_12h",
    "hours_above0_since_freeze",
    "min_temp_12h_c",
]

THAW_HOURS_CAP = 48


def _parse_hourly(hourly: dict) -> dict:
    """Open-Meteo hourly block -> {date: {hour: {sm_0_1, ..., st_6}}}."""
    out: dict = {}
    for i, t in enumerate(hourly["time"]):
        rec = {short: hourly.get(api, [None] * (i + 1))[i] for api, short in _API_VARS.items()}
        out.setdefault(t[:10], {})[str(int(t[11:13]))] = rec
    return out


def fetch_soil_history(start: date, end: date) -> dict:
    """Hourly ecmwf_ifs025 soil from the historical forecast API."""
    resp = _get("https://historical-forecast-api.open-meteo.com/v1/forecast", params={
        "latitude": LAT, "longitude": LON,
        "start_date": start.isoformat(), "end_date": end.isoformat(),
        "hourly": ",".join(_API_VARS), "timezone": "America/New_York",
        "models": "ecmwf_ifs025",
    })
    return _parse_hourly(resp.json()["hourly"])


def fetch_soil_forecast() -> dict:
    """Hourly ecmwf_ifs025 soil for today and the next 6 days."""
    resp = _get("https://api.open-meteo.com/v1/forecast", params={
        "latitude": LAT, "longitude": LON,
        "hourly": ",".join(_API_VARS), "timezone": "America/New_York",
        "forecast_days": 7, "models": "ecmwf_ifs025",
    })
    return _parse_hourly(resp.json()["hourly"])


def load_soil_cache() -> dict:
    if SOIL_HOURLY_CACHE.exists():
        with open(SOIL_HOURLY_CACHE) as f:
            return json.load(f)
    return {}


def save_soil_cache(cache: dict) -> None:
    with open(SOIL_HOURLY_CACHE, "w") as f:
        json.dump(dict(sorted(cache.items())), f, separators=(",", ":"))


def extend_soil_cache(start: date, end: date) -> dict:
    """Fetch the days from start to end that the cache does not have yet."""
    cache = load_soil_cache()
    missing = [start + timedelta(days=i) for i in range((end - start).days + 1)
               if (start + timedelta(days=i)).isoformat() not in cache]
    if missing:
        print(f"Fetching hourly ecmwf_ifs025 soil: {missing[0]} -> {missing[-1]}")
        try:
            cache.update(fetch_soil_history(missing[0], missing[-1]))
            save_soil_cache(cache)
        except Exception as e:
            print(f"  WARNING: hourly soil fetch failed ({e}); training uses the cached days only")
    return cache


def slot_soil(soil_by_date: dict, day: str, hour: int):
    """Soil inputs at the slot hour, or None if any value is missing."""
    rec = (soil_by_date.get(day) or {}).get(str(hour))
    if not rec or any(rec.get(k) is None for k in _API_VARS.values()):
        return None
    return {
        "slot_soil_moisture_0_1cm": rec["sm_0_1"],
        # Same layer weights as the daily surface value in weather.py.
        "slot_soil_moisture_0_9cm": (rec["sm_0_1"] + 2 * rec["sm_1_3"] + 4 * rec["sm_3_9"]) / 7,
        "slot_soil_temp_0cm": rec["st_0"],
        "slot_soil_temp_6cm": rec["st_6"],
    }


def freeze_features(hourly: list, hour: int, prev_hourly: list):
    """Freeze inputs from air temperature. prev_hourly is newest day first.

    Returns None if there is no air temperature at the slot hour.
    """
    seq = []
    for day in reversed((prev_hourly or [])[:2]):
        seq += [r.get("temp_c") for r in sorted(day, key=lambda r: r["hour"])]
    seq += [r.get("temp_c") for r in sorted(hourly, key=lambda r: r["hour"]) if r["hour"] <= hour]
    seq = [t for t in seq if t is not None]
    at_slot = next((r.get("temp_c") for r in hourly if r["hour"] == hour), None)
    if at_slot is None or len(seq) < 2:
        return None
    last12 = seq[-13:-1]
    thaw = 0
    for t in reversed(seq):
        if t <= 0:
            break
        thaw += 1
    return {
        "temp_at_slot_c": at_slot,
        "frozen_hours_12h": sum(1 for t in last12 if t <= 0),
        "hours_above0_since_freeze": min(thaw, THAW_HOURS_CAP),
        "min_temp_12h_c": min(last12),
    }


def build_soil_features(soil_by_date: dict, day: str, hour: int, hourly: list, prev_hourly: list):
    """All soil-model inputs for one slot, or None if an input is missing."""
    soil = slot_soil(soil_by_date, day, hour)
    frz = freeze_features(hourly, hour, prev_hourly)
    if soil is None or frz is None:
        return None
    return {**soil, **frz}
