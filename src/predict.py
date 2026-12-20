"""Daily inference: fetch weather + recent reports, run model, write predictions.json."""

import csv
import json
import os
import re
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import joblib
import pandas as pd
import requests
from bs4 import BeautifulSoup

from features import (
    FEATURE_COLUMNS,
    INTRADAY_FEATURE_COLUMNS,
    AIR_TEMP_MAX_DEFAULT_C,
    AIR_TEMP_MIN_DEFAULT_C,
    SOIL_TEMP_DEFAULT_C,
    TIME_SLOTS,
    build_features,
    build_intraday_features,
)
from fetch_alt_weather import ENSEMBLE_MODELS, _avg_hourly, ensemble_daily_entry
from lake_level import refresh_lake_level
from soil_model import SOIL_FEATURE_COLUMNS, SOIL_MODEL_PATH, build_soil_features, fetch_soil_forecast
from weather import get_forecast, get_historical_forecast

# Two weather models: NBM and Ensemble (Ensemble drives signals and features).
# The headline score comes from the Soil model (see SCORE_ORDER). The IFS model was removed in
# December 2026. ecmwf_ifs025 is still fetched, but only for soil fields.
INTRADAY_MODEL_PATH_NBM = Path(__file__).parent.parent / "model" / "model_intraday_nbm.joblib"
INTRADAY_MODEL_PATH_ENS = Path(__file__).parent.parent / "model" / "model_intraday_ensemble.joblib"
OUTPUT_PATH        = Path(__file__).parent.parent / "docs" / "predictions.json"
DATA_PATH          = Path(__file__).parent.parent / "data" / "mtb_scrape_raw.csv"
SNAPSHOTS_PATH     = Path(__file__).parent.parent / "data" / "feature_snapshots.json"
ENS_CACHE_PATH     = Path(__file__).parent.parent / "data" / "weather_cache_ensemble.json"
LAST_FORECAST_PATH = Path(__file__).parent.parent / "data" / "last_forecast.json"
CREEK_GAUGE_PATH   = Path(__file__).parent.parent / "data" / "creek_gauge.json"
_TRUSTED_PATH      = Path(__file__).parent.parent / "config" / "trusted_users.txt"

TRAINING_FIELDNAMES = ["date", "trail_key", "trail_id", "label", "color",
                       "username", "trusted", "comment"]

TRAILS = {
    "phase1": {"id": "4080717", "name": "Alum Creek Phase 1", "trail_id": 0},
    "phase2": {"id": "4081038", "name": "Alum Creek Phase 2", "trail_id": 1},
}


def _load_trusted():
    lines = _TRUSTED_PATH.read_text().splitlines()
    return {l.strip() for l in lines if l.strip() and not l.startswith("#")}


TRUSTED_USERS = _load_trusted()

MTBPROJECT_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
    "X-Requested-With": "XMLHttpRequest",
}

LABEL_NAMES = {0: "Bad/Closed", 1: "Minor Issues", 2: "All Clear"}

SLOT_LABELS = {7: "7am", 11: "11am", 15: "3pm", 19: "7pm"}


def fetch_recent_report(trail_id: str):
    """Return the most recent condition report, or None."""
    try:
        resp = requests.get(
            f"https://www.mtbproject.com/ajax/public/trail/conditions/{trail_id}",
            headers=MTBPROJECT_HEADERS,
            timeout=15,
        )
        resp.raise_for_status()
    except Exception:
        return None

    soup = BeautifulSoup(resp.text, "html.parser")
    div = soup.find("div", class_="mb-1")
    if not div:
        return None

    img = div.find("img", class_="condition")
    if not img:
        return None

    color = img["src"].split("/")[-1].replace(".svg", "")
    color_to_label = {"green": 2, "yellow": 1, "red": 0}
    label = color_to_label.get(color, 1)

    text = div.get_text(separator=" ", strip=True)

    date_str = None
    m = re.search(
        r"(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+(\d{1,2}),?\s+(\d{4})",
        text,
    )
    if m:
        try:
            dt = datetime.strptime(m.group(0).replace(",", ""), "%b %d %Y")
            date_str = dt.strftime("%Y-%m-%d")
        except ValueError:
            pass

    hours_ago = None
    hm = re.search(r"(\d+)\s+hour", text)
    dm = re.search(r"(\d+)\s+day", text)
    if hm:
        hours_ago = int(hm.group(1))
        date_str = date.today().isoformat()
    elif re.search(r"(\d+)\s+minute", text):
        hours_ago = 0
        date_str = date.today().isoformat()
    elif dm:
        days = int(dm.group(1))
        hours_ago = days * 24
        from datetime import timedelta
        date_str = (date.today() - timedelta(days=days)).isoformat()

    user_link = div.find("a", href=re.compile(r"/user/"))
    username = ""
    if user_link:
        um = re.search(r"/user/\d+/(.+)$", user_link["href"])
        if um:
            username = um.group(1)

    comment = re.sub(r"(All Clear|Minor Issues|Bad / Closed)\s*", "", text)
    comment = re.sub(
        r"(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{1,2},?\s+\d{4}:\s*",
        "", comment,
    )
    comment = re.sub(r"\s*—\s*.+$", "", comment).strip()

    return {
        "date": date_str,
        "hours_ago": hours_ago,
        "color": color,
        "label": label,
        "username": username,
        "trusted": username in TRUSTED_USERS,
        "comment": comment,
    }


def prior_report_for_day(report, forecast_day_offset: int):
    """Build the prior_report dict for build_features, adjusted for forecast horizon."""
    if not report:
        return None
    if report.get("hours_ago") is not None:
        base_days = max(1, report["hours_ago"] // 24)
    elif report.get("date"):
        base_days = max(1, (date.today() - date.fromisoformat(report["date"])).days)
    else:
        return None
    return {"label": report["label"], "days_ago": min(base_days + forecast_day_offset, 30)}


def good_score(proba, classes):
    """Good-conditions score derived from class probabilities."""
    cl = list(classes)
    score = 0.0
    if 2 in cl: score += proba[cl.index(2)]
    if 1 in cl: score += 0.5 * proba[cl.index(1)]
    return round(score, 3)


def weather_signal(fday, feats):
    if fday["precip_mm"] > 5:
        return f'{fday["precip_mm"]:.1f}mm rain forecast'
    elif feats["precip_1d_mm"] > 5:
        return f'{feats["precip_1d_mm"]:.1f}mm rain yesterday'
    elif feats["consecutive_dry_days"] >= 3:
        return f'{feats["consecutive_dry_days"]} dry days'
    return f'Soil {feats["soil_moisture"]:.2f}'


def predict_slots(intraday_model, history, fday, hourly, trail_id, prior_report=None,
                  history_hourly=None):
    """Return 4 time-slot predictions for a single day."""
    slots = []
    for hour in TIME_SLOTS:
        ifeats = build_intraday_features(history, fday, hourly, hour, trail_id, prior_report, history_hourly)
        X = pd.DataFrame([[ifeats[col] for col in INTRADAY_FEATURE_COLUMNS]],
                         columns=INTRADAY_FEATURE_COLUMNS)
        proba = intraday_model.predict_proba(X)[0].tolist()
        slots.append({
            "slot": SLOT_LABELS[hour],
            "hour": hour,
            "score": good_score(proba, intraday_model.classes_),
            "proba": [round(p, 3) for p in proba],
            "precip_midnight_to_slot_mm": round(ifeats["precip_midnight_to_slot_mm"], 1),
            "precip_3h_before_slot_mm": round(ifeats["precip_3h_before_slot_mm"], 1),
            "features": {k: round(v, 4) if isinstance(v, float) else v
                         for k, v in ifeats.items() if k in INTRADAY_FEATURE_COLUMNS},
        })
    return slots


def load_snapshots() -> dict:
    if SNAPSHOTS_PATH.exists():
        with open(SNAPSHOTS_PATH) as f:
            return json.load(f)
    return {"daily": {}, "intraday": {}}


def save_snapshots(snapshots: dict):
    with open(SNAPSHOTS_PATH, "w") as f:
        json.dump(snapshots, f, indent=2)


def append_to_training(trail_key: str, trail_id: int, report: dict):
    """Append a live-fetched report to mtb_scrape_raw.csv if not already present."""
    if not report or not report.get("date"):
        return
    existing_keys = set()
    if DATA_PATH.exists():
        with open(DATA_PATH, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                existing_keys.add((row["date"], row["trail_key"]))
    if (report["date"], trail_key) in existing_keys:
        return
    with open(DATA_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=TRAINING_FIELDNAMES)
        writer.writerow({
            "date": report["date"],
            "trail_key": trail_key,
            "trail_id": trail_id,
            "label": report["label"],
            "color": report["color"],
            "username": report.get("username", ""),
            "trusted": report.get("trusted", False),
            "comment": report.get("comment", ""),
        })
    print(f"  New training record: {trail_key} {report['date']} {report['color']}")


def _average_forecasts(
    forecast_list: list,
    hourly_list: list,
) -> tuple:
    """Average daily forecast and hourly precip across multiple models.

    Averages precip and temps across models. Soil fields are left None —
    caller is responsible for injecting soil from the ecmwf_ifs025 soil
    forecast after this call. Sunrise/sunset taken from first model.
    """
    if not forecast_list:
        return [], {}

    n_days = max(len(fl) for fl in forecast_list)
    averaged_daily = []

    for i in range(n_days):
        entries = [fl[i] for fl in forecast_list if i < len(fl)]
        if not entries:
            continue

        def _avg_f(field, _entries=entries):
            vals = [e[field] for e in _entries if e.get(field) is not None]
            return sum(vals) / len(vals) if vals else None

        first = forecast_list[0][i] if i < len(forecast_list[0]) else entries[0]
        averaged_daily.append({
            "date":               entries[0]["date"],
            "precip_mm":          _avg_f("precip_mm") or 0.0,
            "temp_max_c":         _avg_f("temp_max_c"),
            "temp_min_c":         _avg_f("temp_min_c"),
            "soil_moisture":      None,  # injected from ecmwf_ifs025 soil after this call
            "soil_moisture_deep": None,
            "precip_prob_pct":    _avg_f("precip_prob_pct"),
            "sunrise":            first.get("sunrise"),
            "sunset":             first.get("sunset"),
        })

    # Average hourly precip across models
    all_dates: set = set()
    for hd in hourly_list:
        all_dates.update(hd.keys())

    averaged_hourly: dict = {}
    for d in sorted(all_dates):
        per_model = [hd[d] for hd in hourly_list if d in hd]
        if not per_model:
            continue
        max_len = max(len(h) for h in per_model)
        averaged_hourly[d] = [
            {
                "hour": j,
                "precip_mm": (
                    sum(h[j]["precip_mm"] for h in per_model if j < len(h))
                    / len([h for h in per_model if j < len(h)])
                ),
            }
            for j in range(max_len)
        ]

    return averaged_daily, averaged_hourly


_SOIL_FIELDS = ("soil_moisture", "soil_moisture_deep",
                "soil_temp_0cm", "soil_temp_6cm", "soil_temp_18cm")


def _overlay_soil(entries: list, soil_entries: list) -> None:
    """Fill missing soil fields in entries from ecmwf_ifs025 entries with the same date.

    Only soil fields are copied. No other ecmwf_ifs025 value is used.
    """
    soil_by_date = {r["date"]: r for r in soil_entries}
    for entry in entries:
        src = soil_by_date.get(entry.get("date"), {})
        for field in _SOIL_FIELDS:
            if entry.get(field) is None and src.get(field) is not None:
                entry[field] = src[field]


# Order of models for the headline score. The Soil model is first; NBM is the
# fallback because the Soil model uses NBM air temperature.
SCORE_ORDER = ("soil", "nbm", "ensemble")


def _headline_model(model_scores: dict) -> str:
    """First model in SCORE_ORDER that has a day score."""
    return next((m for m in SCORE_ORDER if model_scores.get(m) is not None), SCORE_ORDER[-1])


def predict_soil_slots(soil_model, soil_hourly: dict, day: str, hourly: list, prev_hourly: list) -> list:
    """Soil-model score and inputs for each slot; (None, None) where an input is missing."""
    out = []
    for hour in TIME_SLOTS:
        f = build_soil_features(soil_hourly, day, hour, hourly, prev_hourly) if (soil_model and hourly) else None
        if f is None:
            out.append((None, None))
            continue
        X = pd.DataFrame([[f[c] for c in SOIL_FEATURE_COLUMNS]], columns=SOIL_FEATURE_COLUMNS)
        out.append((round(float(soil_model.predict_proba(X)[0][1]), 3), {
            "moisture_0_9cm": round(f["slot_soil_moisture_0_9cm"], 3),
            "soil_temp_0cm": round(f["slot_soil_temp_0cm"], 1),
            "frozen_hours_12h": f["frozen_hours_12h"],
            "hours_above0_since_freeze": f["hours_above0_since_freeze"],
        }))
    return out


def _load_ens_history(today: date) -> tuple:
    """Return 14 days of ensemble weather history and the number of missing days.

    Days come from the ensemble training cache. The cache is extended only at
    retrain, so days after its last date are fetched now from ENSEMBLE_MODELS
    and averaged the same way as fetch_alt_weather.py does. A day that no
    ensemble model returns stays missing (no fill from another model).
    """
    ens_data: dict = {}
    if ENS_CACHE_PATH.exists():
        with open(ENS_CACHE_PATH) as f:
            ens_data = json.load(f)
    hf_daily  = ens_data.get("hf_daily",  {})
    hf_hourly = ens_data.get("hf_hourly", {})

    days = [(today - timedelta(days=i)).isoformat() for i in range(14, 0, -1)]
    missing = [d for d in days if d not in hf_daily or not hf_hourly.get(d)]
    live_daily: dict = {}
    live_hourly: dict = {}
    if missing:
        print(f"  Ensemble cache lacks {len(missing)} history day(s); fetching them")
        per_model_daily: dict = {}
        per_model_hourly: dict = {}
        for mdl in ENSEMBLE_MODELS:
            try:
                dl, hl = get_historical_forecast(date.fromisoformat(missing[0]),
                                                 date.fromisoformat(missing[-1]), model=mdl)
                per_model_daily[mdl] = {r["date"]: r for r in dl}
                per_model_hourly[mdl] = hl
            except Exception as e:
                print(f"  Warning: {mdl} history fetch failed: {e}")
        for d in missing:
            entries = [per_model_daily[m][d] for m in per_model_daily if d in per_model_daily[m]]
            if entries:
                live_daily[d] = ensemble_daily_entry(d, entries)
            averaged = _avg_hourly(per_model_hourly, d)
            if averaged:
                live_hourly[d] = averaged

    history_ens: list = []
    hist_hourly_ens: dict = {}
    n_missing = 0
    for d in days:
        entry = hf_daily.get(d) or live_daily.get(d)
        if entry:
            history_ens.append(dict(entry))
        else:
            n_missing += 1
        hourly = hf_hourly.get(d) or live_hourly.get(d)
        if hourly:
            hist_hourly_ens[d] = hourly
    if n_missing:
        print(f"  WARNING: ensemble history is missing {n_missing} of 14 day(s); "
              f"the Ensemble model is not used and NBM is the primary model")
    return history_ens, hist_hourly_ens, n_missing


def _prev_hourly(target: date, all_h: dict) -> list:
    """Return hourly records for the 7 days before target from all_h."""
    result = []
    for i in range(1, 8):
        h = all_h.get((target - timedelta(days=i)).isoformat())
        if h:
            result.append(h)
    return result


def _refresh_creek_gauge(today: date) -> None:
    """Fetch any missing gauge days up to yesterday and update the cache file."""
    import urllib.request
    from collections import defaultdict
    cache = json.load(open(CREEK_GAUGE_PATH)) if CREEK_GAUGE_PATH.exists() else {"site": "03228805", "param": "gage_height_ft", "daily_peak": {}}
    daily_peak = cache.setdefault("daily_peak", {})
    yesterday = (today - timedelta(days=1)).isoformat()
    if yesterday in daily_peak:
        return  # already up to date
    cached_dates = sorted(daily_peak.keys())
    start = (date.fromisoformat(cached_dates[-1]) + timedelta(days=1)).isoformat() if cached_dates else (today - timedelta(days=14)).isoformat()
    url = (f"https://nwis.waterservices.usgs.gov/nwis/iv/?format=json"
           f"&sites=03228805&startDT={start}&endDT={yesterday}&parameterCd=00065")
    try:
        with urllib.request.urlopen(url, timeout=30) as r:
            data = json.load(r)
        vals = data["value"]["timeSeries"][0]["values"][0]["value"]
        by_day = defaultdict(list)
        for v in vals:
            if v["value"] not in ("-999999", ""):
                by_day[v["dateTime"][:10]].append(float(v["value"]))
        for d, vs in by_day.items():
            daily_peak[d] = round(max(vs), 2)
        cache["daily_peak"] = daily_peak
        CREEK_GAUGE_PATH.write_text(json.dumps(cache, indent=2))
    except Exception as e:
        print(f"  Warning: creek gauge refresh failed ({e})")


def _inject_creek_gauge(history: list) -> None:
    """Add creek_peak_ft to each daily entry in a history list in-place."""
    if not CREEK_GAUGE_PATH.exists():
        return
    daily_peak = json.load(open(CREEK_GAUGE_PATH)).get("daily_peak", {})
    for entry in history:
        entry["creek_peak_ft"] = daily_peak.get(entry.get("date"))


def _carry_creek_forward(history: list) -> tuple:
    """Fill trailing days with no gauge reading with the last observed peak.

    The gauge has data only up to yesterday (or less if the refresh failed),
    and forecast days have none. An empty value makes creek_peak_1d_ft 0.0,
    which the models read as a dry creek: an optimistic default. Holding the
    last observed peak is pessimistic, because the creek mostly falls after a
    peak. Returns (last observed peak or None, number of trailing days filled).
    """
    last_i = next((i for i in range(len(history) - 1, -1, -1)
                   if history[i].get("creek_peak_ft") is not None), None)
    if last_i is None:
        return None, 0
    last = history[last_i]["creek_peak_ft"]
    for entry in history[last_i + 1:]:
        entry["creek_peak_ft"] = last
    return last, len(history) - 1 - last_i


def _confirmed_history(src_forecast: list, src_history: list, before: str,
                       last_surface: float, last_deep: float, creek_last) -> list:
    """History plus the forecast days of the same source before `before`."""
    return src_history + [
        {
            "date":               f["date"],
            "precip_mm":          f["precip_mm"],
            "temp_max_c":         f["temp_max_c"],
            "temp_min_c":         f["temp_min_c"],
            "soil_moisture":      (f["soil_moisture"] if f.get("soil_moisture") is not None
                                   else last_surface),
            "soil_moisture_deep": (f.get("soil_moisture_deep") if f.get("soil_moisture_deep") is not None
                                   else last_deep),
            # Soil temperature of each forecast day (ecmwf_ifs025, at midnight).
            # Without these, build_features() took the last history day's
            # value, so every forecast day had the same soil temperature.
            # A missing value stays None; build_features() then uses the
            # latest earlier day (main() logs a warning for that case).
            "soil_temp_0cm":      f.get("soil_temp_0cm"),
            "soil_temp_6cm":      f.get("soil_temp_6cm"),
            "soil_temp_18cm":     f.get("soil_temp_18cm"),
            # No gauge reading for future days: hold the last observed peak
            # (see _carry_creek_forward).
            "creek_peak_ft":      creek_last,
        }
        for f in src_forecast if f["date"] < before
    ]


def _rain_signals(hist: list) -> tuple:
    """Return (precip_2d, rain_3d_to_7d) in mm from a history list."""
    precip_2d = round(sum(r["precip_mm"] for r in hist[-2:]), 1) if len(hist) >= 2 else 0.0
    rain_7d = round(sum(r.get("rain_mm", r["precip_mm"]) for r in hist[-7:]), 1)
    return precip_2d, round(rain_7d - precip_2d, 1)


def _hsr(slots, j):
    f = slots[j].get("features", {}) if slots else {}
    v = f.get("hours_since_rain")
    return round(v) if v is not None else None


def main():
    OUTPUT_PATH.parent.mkdir(exist_ok=True)
    intraday_model_nbm = joblib.load(INTRADAY_MODEL_PATH_NBM) if INTRADAY_MODEL_PATH_NBM.exists() else None
    intraday_model_ens = joblib.load(INTRADAY_MODEL_PATH_ENS) if INTRADAY_MODEL_PATH_ENS.exists() else None
    models = {"nbm": intraday_model_nbm, "ensemble": intraday_model_ens}
    # Soil model: the headline score (see SCORE_ORDER).
    soil_model = joblib.load(SOIL_MODEL_PATH) if SOIL_MODEL_PATH.exists() else None

    today    = date.today()
    tomorrow = today + timedelta(days=1)

    # ── Soil: ecmwf_ifs025, soil fields only ──────────────────────────────
    # The other NWP models do not give reliable soil data, so both models take
    # soil moisture and soil temperature from ecmwf_ifs025 (see CLAUDE.md).
    # No other ecmwf_ifs025 value (rain, temperature) is used.
    print("Fetching ecmwf_ifs025 soil forecast/history...")
    soil_forecast, _ = get_forecast(model="ecmwf_ifs025")
    soil_history, _ = get_historical_forecast(
        today - timedelta(days=14), today - timedelta(days=1),
        model="ecmwf_ifs025",
    )
    soil_hourly = {}
    if soil_model is None:
        print("  WARNING: model/model_soil.joblib is missing; soil model scores are null")
    else:
        try:
            soil_hourly = fetch_soil_forecast()
        except Exception as e:
            print(f"  WARNING: hourly ecmwf_ifs025 soil fetch failed ({e}); soil model scores are null")

    # ── NBM ───────────────────────────────────────────────────────────────
    print("Fetching NBM forecast/history...")
    try:
        forecast_nbm, hourly_by_date_nbm = get_forecast(model="ncep_nbm_conus")
        history_nbm, hist_hourly_nbm = get_historical_forecast(
            today - timedelta(days=14), today - timedelta(days=1),
            model="ncep_nbm_conus",
        )
    except Exception as e:
        print(f"  WARNING: NBM fetch failed ({e}); NBM scores are null")
        forecast_nbm, hourly_by_date_nbm, history_nbm, hist_hourly_nbm = [], {}, [], {}
    _overlay_soil(history_nbm, soil_history)
    _overlay_soil(forecast_nbm, soil_forecast)

    # ── Ensemble: average ENSEMBLE_MODELS forecasts ────────────────────────────
    print(f"Fetching ensemble forecasts ({len(ENSEMBLE_MODELS)} models)...")
    _ens_forecasts: list = []
    _ens_hourlies:  list = []
    for mdl in ENSEMBLE_MODELS:
        try:
            _f, _h = get_forecast(model=mdl)
            _ens_forecasts.append(_f)
            _ens_hourlies.append(_h)
            print(f"  {mdl}: ok")
        except Exception as e:
            print(f"  Warning: {mdl} forecast failed: {e}")

    forecast_ens, hourly_by_date_ens = [], {}
    if _ens_forecasts:
        forecast_ens, hourly_by_date_ens = _average_forecasts(_ens_forecasts, _ens_hourlies)
        _overlay_soil(forecast_ens, soil_forecast)
    else:
        print("  WARNING: all ensemble forecasts failed; NBM is the primary model")

    # Ensemble history from the pre-built cache, plus live days after its end
    history_ens, hist_hourly_ens, ens_missing = _load_ens_history(today)
    _overlay_soil(history_ens, soil_history)
    if ens_missing:
        forecast_ens, hourly_by_date_ens = [], {}

    sources = {
        "nbm":      {"forecast": forecast_nbm, "hourly": hourly_by_date_nbm,
                     "history": history_nbm,   "all_hourly": {**hist_hourly_nbm, **hourly_by_date_nbm}},
        "ensemble": {"forecast": forecast_ens, "hourly": hourly_by_date_ens,
                     "history": history_ens,   "all_hourly": {**hist_hourly_ens, **hourly_by_date_ens}},
    }
    for src in sources.values():
        src["by_date"] = {f["date"]: f for f in src["forecast"]}
    usable = [k for k in ("ensemble", "nbm") if models[k] and sources[k]["forecast"]]
    if not usable:
        raise SystemExit("ERROR: no usable model: NBM and Ensemble forecasts or models are missing. "
                         "predictions.json is not changed.")
    primary = usable[0]
    if primary != "ensemble":
        print(f"  WARNING: Ensemble model unavailable; {primary.upper()} is the primary model")
    driver = sources[primary]["forecast"]

    # Creek gauge: refresh cache with any missing recent days, then inject into history
    _refresh_creek_gauge(today)
    for src in sources.values():
        _inject_creek_gauge(src["history"])
    # The gauge is shared by both models (it is not weather data), so one
    # carried-forward value serves each history.
    creek_last, creek_gap = _carry_creek_forward(sources[primary]["history"])
    for k, src in sources.items():
        if k != primary:
            _carry_creek_forward(src["history"])
    if creek_last is None:
        print("  WARNING: no creek gauge data in history; creek features default to 0.0 ft")
    elif creek_gap:
        print(f"  WARNING: creek gauge has no data for the last {creek_gap} history day(s); "
              f"holding last peak {creek_last} ft")

    with open(LAST_FORECAST_PATH, "w") as f:
        json.dump({
            "generated_at": datetime.utcnow().isoformat() + "Z",
            "source": primary,
            "daily": driver,
            "hourly_today": sources[primary]["hourly"].get(today.isoformat(), []),
            "hourly_tomorrow": sources[primary]["hourly"].get(tomorrow.isoformat(), []),
            "hourly_history": {d: h for d, h in sources[primary]["all_hourly"].items()
                               if d < today.isoformat()},
        }, f, indent=2)

    results = {}
    snapshots = load_snapshots()

    # Fallback soil values if Open-Meteo soil is missing for a forecast day
    last_surface = next((r["soil_moisture"] for r in reversed(soil_history)
                         if r.get("soil_moisture") is not None), 0.20)
    last_deep = next((r.get("soil_moisture_deep") for r in reversed(soil_history)
                      if r.get("soil_moisture_deep") is not None), 0.25)

    no_soil_temp = [f["date"] for f in soil_forecast
                    if any(f.get(c) is None for c in ("soil_temp_0cm", "soil_temp_6cm", "soil_temp_18cm"))]
    if no_soil_temp:
        print(f"  WARNING: ecmwf_ifs025 forecast has no soil temp for {', '.join(no_soil_temp)}; "
              "later days use the latest earlier soil temp")

    for key, trail in TRAILS.items():
        recent_report = fetch_recent_report(trail["id"])
        append_to_training(key, trail["trail_id"], recent_report)
        time.sleep(0.5)

        days = []
        for i, pday in enumerate(driver):
            day_date   = pday["date"]
            label_date = date.fromisoformat(day_date)
            prior      = prior_report_for_day(recent_report, i)

            # Per-model inputs for this day. Each model uses only its own weather.
            per = {}
            for k, src in sources.items():
                fday = src["by_date"].get(day_date)
                if fday is None:
                    continue
                hist = (src["history"] if i == 0 else
                        _confirmed_history(src["forecast"], src["history"], day_date,
                                           last_surface, last_deep, creek_last))
                per[k] = {"fday": fday, "hist": hist,
                          "hourly": src["hourly"].get(day_date, []),
                          "ph": _prev_hourly(label_date, src["all_hourly"])}
            p = per[primary]

            if i == 0:
                day_name = "Today"
            elif i == 1:
                day_name = "Tomorrow"
            else:
                day_name = label_date.strftime("%a %b %-d")

            # The primary weather model (Ensemble) drives all UX signals/features
            feats = build_features(p["hist"], p["fday"], trail["trail_id"], prior)
            if feats["soil_temp_defaulted"]:
                print(f"  WARNING: {key} {day_date}: no soil temp in {primary} history, "
                      f"using default {SOIL_TEMP_DEFAULT_C} C")
            if feats["air_temp_defaulted"]:
                print(f"  WARNING: {key} {day_date}: no {primary} forecast air temp, "
                      f"using default {AIR_TEMP_MAX_DEFAULT_C}/{AIR_TEMP_MIN_DEFAULT_C} C")

            rain = {k: _rain_signals(v["hist"]) for k, v in per.items()}
            day_entry = {
                "date": day_date,
                "day_name": day_name,
                "signal": weather_signal(p["fday"], feats),
                "forecast_precip_mm": p["fday"]["precip_mm"],
                "signals": {
                    "forecast_precip_mm": round(p["fday"]["precip_mm"] or 0.0, 1),
                    "precip_2d_mm": rain[primary][0],
                    "soil_moisture": round(feats["soil_moisture"], 3),
                    "soil_moisture_deep": round(feats["soil_moisture_deep"], 3),
                    "sunrise": p["fday"].get("sunrise"),
                    "sunset": p["fday"].get("sunset"),
                    "soil_temp_defaulted": feats["soil_temp_defaulted"],
                    "air_temp_defaulted": feats["air_temp_defaulted"],
                    # Days before this one with no gauge reading that use the
                    # last observed creek peak. -1 = no gauge data at all.
                    "creek_carried_forward_days": (creek_gap + i) if creek_last is not None else -1,
                    # Model that gives "score": "soil", or "nbm" / "ensemble" when
                    # the Soil model has no score for the day (see SCORE_ORDER).
                    "primary_model": primary,
                    # Weather source for signals and features: "ensemble", or "nbm"
                    # when the Ensemble model could not run.
                    "weather_model": primary,
                },
                "features": {k: round(v, 4) if isinstance(v, float) else v
                             for k, v in feats.items() if k in FEATURE_COLUMNS},
                "model_signals": {
                    k: ({"forecast_precip_mm": round(per[k]["fday"]["precip_mm"] or 0.0, 1),
                         "precip_2d": rain[k][0], "rain_3d_to_7d_mm": rain[k][1]}
                        if k in per else None)
                    for k in ("nbm", "ensemble")
                },
            }

            # Intraday slots for every forecast day, for each usable model
            slots = {
                k: predict_slots(models[k], v["hist"], v["fday"], v["hourly"],
                                 trail["trail_id"], prior, v["ph"])
                for k, v in per.items() if models[k] and v["hourly"]
            }

            pn = per.get("nbm") or {}
            soil_slots = predict_soil_slots(soil_model, soil_hourly, day_date,
                                            pn.get("hourly") or [], pn.get("ph") or [])
            soil_missing = any(sc is None for sc, _ in soil_slots)
            day_entry["signals"]["soil_model_missing"] = soil_missing
            if soil_missing and soil_model is not None:
                print(f"  WARNING: {key} {day_date}: soil model has no input for "
                      f"{sum(sc is None for sc, _ in soil_slots)} slot(s); those soil scores are null")

            if primary in slots:
                main_slots = slots[primary]
                # Annotate each slot with both scores and per-model forecast precip
                for j, slot in enumerate(main_slots):
                    slot["model_scores"] = {
                        k: slots[k][j]["score"] if k in slots else None
                        for k in ("nbm", "ensemble")
                    }
                    slot["model_scores"]["soil"] = soil_slots[j][0]
                    slot["soil_inputs"] = soil_slots[j][1]
                    slot["model_precip"] = {
                        k: ({"fcst": slots[k][j]["precip_midnight_to_slot_mm"],
                             "precip_2d": rain[k][0], "hours_since_rain": _hsr(slots[k], j),
                             "rain_3d_to_7d_mm": rain[k][1]}
                            if k in slots else None)
                        for k in ("nbm", "ensemble")
                    }

                # Write-once snapshot uses the primary model's features
                for hour in TIME_SLOTS:
                    snap_key = f"{key}:{day_date}:{hour}"
                    if snap_key not in snapshots["intraday"]:
                        ifeats = build_intraday_features(
                            p["hist"], p["fday"], p["hourly"], hour,
                            trail["trail_id"], prior, p["ph"],
                        )
                        snapshots["intraday"][snap_key] = {c: ifeats[c] for c in INTRADAY_FEATURE_COLUMNS}

                day_scores = {k: round(sum(s["score"] for s in sl) / len(sl), 3)
                              for k, sl in slots.items()}
                day_entry["slots"] = main_slots
                day_entry["model_scores"] = {k: day_scores.get(k) for k in ("nbm", "ensemble")}
                day_entry["model_scores"]["soil"] = (
                    None if soil_missing else round(sum(sc for sc, _ in soil_slots) / len(soil_slots), 3))
                # Headline score: the first model in SCORE_ORDER with a score for
                # every slot of the day. The whole day uses one model.
                headline = _headline_model(day_entry["model_scores"])
                if headline != SCORE_ORDER[0]:
                    print(f"  WARNING: {key} {day_date}: Soil model has no score; "
                          f"{headline.upper()} is the primary score")
                for slot in main_slots:
                    slot["score"] = slot["model_scores"][headline]
                day_entry["score"] = day_entry["model_scores"][headline]
                day_entry["signals"]["primary_model"] = headline
            else:
                day_entry["score"] = None

            days.append(day_entry)

        results[key] = {
            "trail_name": trail["name"],
            "days": days,
            "recent_report": recent_report,
        }

    # Alum Creek Lake level: only keeps the daily history in data/lake_level.json
    # (a model feature candidate, see scripts/eval_lake_feature.py). Not a model
    # input and not shown on the site.
    try:
        lake = refresh_lake_level()
        if lake:
            print(f"  Lake level: {lake['elevation_ft']} ft ({lake['trend']})")
    except Exception as e:
        print(f"  Warning: lake level refresh failed ({e})")

    output = {
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "trails": results,
    }

    with open(OUTPUT_PATH, "w") as f:
        json.dump(output, f, indent=2)

    save_snapshots(snapshots)
    print(f"\nWrote {OUTPUT_PATH}")
    for key, trail_data in results.items():
        print(f"\n{trail_data['trail_name']}:")
        for d in trail_data["days"]:
            ms = d.get("model_scores") or {}
            if d.get("score") is not None:
                bar = "█" * int(d["score"] * 10)
                nbm_s = f" NBM:{ms['nbm']:.0%}" if ms.get("nbm") is not None else ""
                print(f"  {d['day_name']:12s} {bar:10s} {d['score']:.0%}  {d['signal']}{nbm_s}")
            else:
                print(f"  {d['day_name']:12s} {'no data':10s}  {d['signal']}")
            if "slots" in d:
                for slot in d["slots"]:
                    sms = slot.get("model_scores") or {}
                    nbm_s = f" nbm:{sms['nbm']:.0%}" if sms.get("nbm") is not None else ""
                    print(f"    {slot['slot']:6s} {slot['score']:.0%}{nbm_s}")
        rr = trail_data["recent_report"]
        if rr:
            trust = " (TRUSTED)" if rr["trusted"] else ""
            print(f"  Latest report: {rr['color']} by {rr['username']}{trust} on {rr['date']}")


if __name__ == "__main__":
    main()
