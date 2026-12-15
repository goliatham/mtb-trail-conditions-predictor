"""Alum Creek Lake water level from the USACE Huntington District (CWMS Data API).

The lake is a flood-control reservoir. After heavy rain the Corps holds water
back, and the lake rises above its normal pool. A high or rising lake shows
that the watershed around the trails is wet.

This module is display-only: the lake level is NOT a model feature. It keeps a
daily cache in data/lake_level.json so that we can test it as a feature later.
"""

import json
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

LAKE_CACHE_PATH = Path(__file__).parent.parent / "data" / "lake_level.json"

CWMS_URL    = "https://cwms-data.usace.army.mil/cwms-data/timeseries"
CWMS_OFFICE = "LRH"
CWMS_TS     = "AlumCr-Lake.Elev.Inst.15Minutes.0.OBS"
SOURCE_NAME = "USACE Huntington District (CWMS)"
LOCAL_TZ    = ZoneInfo("America/New_York")

# Reference elevations, ft NGVD29, from the CWMS location levels for AlumCr
# (converted from metres and rounded to 0.1 ft).
WINTER_POOL_FT  = 885.0   # Top of Normal / Bottom of Flood
SUMMER_POOL_FT  = 888.0   # Top of Recreation
FLOOD_THREAT_FT = 892.0   # Top of Flood Threat
RECORD_FT       = 898.9   # Top of Record

BACKFILL_START = date(2025, 5, 1)   # same start as the creek gauge cache
CHUNK_DAYS     = 30                 # ~2,900 readings per request
RECENT_DAYS    = 8                  # always re-read this window (for 24h / 7d change)
STALE_HOURS    = 6
STEADY_FT      = 0.1                # |24h change| below this is "steady"


def _fetch(begin: datetime, end: datetime) -> list:
    """Return [(utc_datetime, elevation_ft), ...] for [begin, end]."""
    params = {
        "name": CWMS_TS,
        "office": CWMS_OFFICE,
        "begin": begin.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "end": end.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "format": "json",
        "page-size": 5000,
    }
    r = requests.get(CWMS_URL, params=params, timeout=30)
    r.raise_for_status()
    data = r.json()
    units = data.get("units")
    if units and units != "ft":
        raise ValueError(f"unexpected units {units!r}")
    out = []
    for row in data.get("values") or []:
        t, v = row[0], row[1]
        if v is None:
            continue
        out.append((datetime.fromtimestamp(t / 1000, tz=timezone.utc), float(v)))
    return out


def _daily(readings: list) -> dict:
    """Group readings by local (Eastern) date: {date: {"mean": ft, "max": ft}}."""
    by_day = defaultdict(list)
    for t, v in readings:
        by_day[t.astimezone(LOCAL_TZ).date().isoformat()].append(v)
    return {d: {"mean": round(sum(vs) / len(vs), 2), "max": round(max(vs), 2)}
            for d, vs in by_day.items()}


def _value_near(readings: list, when: datetime, tolerance=timedelta(hours=2)):
    """Return the reading closest to `when`, or None if none is within tolerance."""
    best = min(readings, key=lambda r: abs(r[0] - when), default=None)
    if best is None or abs(best[0] - when) > tolerance:
        return None
    return best[1]


def _status(ft: float) -> str:
    if ft >= FLOOD_THREAT_FT:
        return "high"
    if ft > SUMMER_POOL_FT + 0.5:
        return "above_normal"
    return "normal"


def refresh_lake_level(now: datetime = None) -> dict:
    """Update the daily cache and return the `lake` block for predictions.json.

    Returns None if no current reading is available. The caller must then
    write `lake: null`; the site shows "unavailable".
    """
    now = now or datetime.now(timezone.utc)
    today_local = now.astimezone(LOCAL_TZ).date()

    cache = json.loads(LAKE_CACHE_PATH.read_text()) if LAKE_CACHE_PATH.exists() else {}
    cache.update({"source": SOURCE_NAME, "office": CWMS_OFFICE, "timeseries": CWMS_TS,
                  "units": "ft NGVD29", "note": "daily stats use Eastern local dates"})
    daily = cache.setdefault("daily", {})

    # Backfill missing complete days, oldest first, in chunks. A day with no
    # readings at the source is stored as null so it is not re-requested.
    recent_start = today_local - timedelta(days=RECENT_DAYS)
    missing = [BACKFILL_START + timedelta(days=i)
               for i in range((recent_start - BACKFILL_START).days)]
    missing = [d for d in missing if d.isoformat() not in daily]
    while missing:
        start = missing[0]
        end = min(start + timedelta(days=CHUNK_DAYS), recent_start)
        try:
            readings = _fetch(datetime.combine(start, datetime.min.time(), LOCAL_TZ),
                              datetime.combine(end, datetime.min.time(), LOCAL_TZ))
        except Exception as e:
            print(f"  Warning: lake level backfill {start}..{end} failed ({e})")
            break
        got = _daily(readings)
        for d in missing:
            if d >= end:
                break
            daily[d.isoformat()] = got.get(d.isoformat())
        missing = [d for d in missing if d >= end]

    # Recent window: always re-read. Store only complete days (before today).
    try:
        recent = _fetch(datetime.combine(recent_start, datetime.min.time(), LOCAL_TZ), now)
    except Exception as e:
        print(f"  Warning: lake level fetch failed ({e}); site will show 'unavailable'")
        recent = []
    for d, stats in _daily(recent).items():
        if recent_start.isoformat() <= d < today_local.isoformat():
            daily[d] = stats

    cache["daily"] = dict(sorted(daily.items()))
    LAKE_CACHE_PATH.write_text(json.dumps(cache, indent=2))

    if not recent:
        return None

    t_last, ft = recent[-1]
    ago_24h = _value_near(recent, t_last - timedelta(hours=24))
    ago_7d  = _value_near(recent, t_last - timedelta(days=7))
    change_24h = round(ft - ago_24h, 2) if ago_24h is not None else None
    change_7d  = round(ft - ago_7d, 2) if ago_7d is not None else None
    if change_24h is None:
        trend = None
    elif abs(change_24h) < STEADY_FT:
        trend = "steady"
    else:
        trend = "rising" if change_24h > 0 else "falling"
    age_h = (now - t_last).total_seconds() / 3600
    if age_h > STALE_HOURS:
        print(f"  Warning: latest lake level reading is {age_h:.0f}h old")

    last_14 = sorted(d for d, v in cache["daily"].items()
                     if v and d < today_local.isoformat())[-14:]
    return {
        "name": "Alum Creek Lake",
        "elevation_ft": round(ft, 2),
        "observed_at": t_last.isoformat().replace("+00:00", "Z"),
        "stale": age_h > STALE_HOURS,
        "change_24h_ft": change_24h,
        "change_7d_ft": change_7d,
        "trend": trend,
        "vs_summer_pool_ft": round(ft - SUMMER_POOL_FT, 2),
        "status": _status(ft),
        "levels": {
            "winter_pool_ft": WINTER_POOL_FT,
            "summer_pool_ft": SUMMER_POOL_FT,
            "flood_threat_ft": FLOOD_THREAT_FT,
            "record_ft": RECORD_FT,
        },
        "daily_mean_14d": [{"date": d, "ft": cache["daily"][d]["mean"]} for d in last_14],
        "source": SOURCE_NAME,
    }


if __name__ == "__main__":
    print(json.dumps(refresh_lake_level(), indent=2))
