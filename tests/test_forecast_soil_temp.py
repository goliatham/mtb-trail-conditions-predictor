"""Forecast days must use their own soil temperature, not a flat copy.

Bug (2026-12-19): _confirmed_history() did not copy the soil temperature
fields of forecast days. build_features() takes the latest soil temperature in
the history, so every forecast day used yesterday's value (1.2 C on all days).

Run: python tests/test_forecast_soil_temp.py   (or pytest)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from features import build_features  # noqa: E402
from predict import _confirmed_history  # noqa: E402


def _day(d, t0, t6, t18, sm):
    return {"date": d, "precip_mm": 0.0, "temp_max_c": 5.0, "temp_min_c": -1.0,
            "soil_moisture": sm, "soil_moisture_deep": 0.4,
            "soil_temp_0cm": t0, "soil_temp_6cm": t6, "soil_temp_18cm": t18,
            "creek_peak_ft": 3.0}


HISTORY = [_day("2026-12-17", 0.5, 0.8, 2.0, 0.38),
           _day("2026-12-18", 1.2, 1.2, 2.3, 0.379)]
FORECAST = [_day("2026-12-19", -2.1, 1.0, 2.9, 0.367),
            _day("2026-12-20", -0.5, 0.6, 2.6, 0.360),
            _day("2026-12-21", 3.0, 3.6, 4.1, 0.359)]


def _feats_for(day_date):
    hist = _confirmed_history(FORECAST, HISTORY, day_date, 0.2, 0.25, 3.0)
    fday = next(f for f in FORECAST if f["date"] == day_date)
    return build_features(hist, fday)


def test_forecast_days_use_previous_day_soil_temp():
    # Same rule as training: day D uses the soil values of day D-1.
    f20 = _feats_for("2026-12-20")
    f21 = _feats_for("2026-12-21")
    assert (f20["soil_temp_0cm"], f20["soil_temp_6cm"], f20["soil_temp_18cm"]) == (-2.1, 1.0, 2.9)
    assert (f21["soil_temp_0cm"], f21["soil_temp_6cm"], f21["soil_temp_18cm"]) == (-0.5, 0.6, 2.6)
    assert f20["soil_moisture"] == 0.367
    assert not f20["soil_temp_defaulted"]


def test_missing_forecast_soil_temp_uses_latest_earlier_day():
    forecast = [dict(f) for f in FORECAST]
    forecast[1]["soil_temp_0cm"] = None
    hist = _confirmed_history(forecast, HISTORY, "2026-12-21", 0.2, 0.25, 3.0)
    feats = build_features(hist, forecast[2])
    assert feats["soil_temp_0cm"] == -2.1   # from 2026-12-19, not None or a crash
    assert feats["soil_temp_6cm"] == 0.6


if __name__ == "__main__":
    test_forecast_days_use_previous_day_soil_temp()
    test_missing_forecast_soil_temp_uses_latest_earlier_day()
    print("OK")
