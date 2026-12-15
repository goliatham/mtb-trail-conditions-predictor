"""CI only: validate the shape of docs/predictions.json that docs/index.html reads.

Usage:
    python scripts/ci/validate_predictions.py [path]
"""
import json
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "docs" / "predictions.json"

TRAILS = ("phase1", "phase2")
MIN_DAYS = 7
SLOTS = 4
MODEL_KEYS = {"ifs", "nbm", "ensemble"}

errors = []


def err(where, msg):
    errors.append(f"{where}: {msg}")


def is_prob(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and 0.0 <= v <= 1.0


def check_scores(where, scores):
    if not isinstance(scores, dict) or set(scores) != MODEL_KEYS:
        err(where, f"model_scores keys must be {sorted(MODEL_KEYS)}, got {scores!r}")
        return
    if not is_prob(scores["ensemble"]):
        err(where, f"model_scores.ensemble must be in [0, 1], got {scores['ensemble']!r}")
    for k in ("ifs", "nbm"):
        if scores[k] is not None and not is_prob(scores[k]):
            err(where, f"model_scores.{k} must be null or in [0, 1], got {scores[k]!r}")


def check_slot(where, slot):
    for key in ("slot", "hour", "score", "features", "model_scores", "model_precip"):
        if key not in slot:
            err(where, f"missing '{key}'")
    if not is_prob(slot.get("score")):
        err(where, f"score must be in [0, 1], got {slot.get('score')!r}")
    if not isinstance(slot.get("hour"), int) or not 0 <= slot.get("hour", -1) <= 23:
        err(where, f"hour must be an int 0-23, got {slot.get('hour')!r}")
    if not isinstance(slot.get("features"), dict) or not slot.get("features"):
        err(where, "features must be a non-empty object")
    if "model_scores" in slot:
        check_scores(where, slot["model_scores"])
    mp = slot.get("model_precip")
    if mp is not None and (not isinstance(mp, dict) or set(mp) != MODEL_KEYS):
        err(where, f"model_precip keys must be {sorted(MODEL_KEYS)}")


def check_day(where, day):
    for key in ("date", "day_name", "signal", "forecast_precip_mm", "signals",
                "features", "score", "slots", "model_scores"):
        if key not in day:
            err(where, f"missing '{key}'")
    if not is_prob(day.get("score")):
        err(where, f"score must be in [0, 1], got {day.get('score')!r}")
    sig = day.get("signals") or {}
    for flag in ("soil_temp_defaulted", "air_temp_defaulted"):
        if flag not in sig or not isinstance(sig[flag], bool):
            err(where, f"signals.{flag} must be true or false, got {sig.get(flag)!r}")
    slots = day.get("slots")
    if not isinstance(slots, list) or len(slots) != SLOTS:
        err(where, f"slots must be a list of {SLOTS}, got {slots!r:.80}")
        return
    hours = [s.get("hour") for s in slots]
    if hours != sorted(hours) or len(set(hours)) != len(hours):
        err(where, f"slot hours must be unique and ascending, got {hours}")
    for s in slots:
        check_slot(f"{where} slot {s.get('slot')}", s)
    if "model_scores" in day:
        check_scores(where, day["model_scores"])
        mean = sum(s["score"] for s in slots if is_prob(s.get("score"))) / SLOTS
        if is_prob(day.get("score")) and abs(mean - day["score"]) > 0.002:
            err(where, f"day score {day['score']} is not the mean of slot scores ({mean:.3f})")


def is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def check_lake(lake):
    """`lake` is required; null means the lake level was unavailable."""
    if lake is None:
        print("lake: null (unavailable)")
        return
    if not isinstance(lake, dict):
        err("lake", f"must be an object or null, got {lake!r:.80}")
        return
    for key in ("elevation_ft", "vs_summer_pool_ft"):
        if not is_num(lake.get(key)):
            err("lake", f"{key} must be a number, got {lake.get(key)!r}")
    for key in ("change_24h_ft", "change_7d_ft"):
        if lake.get(key) is not None and not is_num(lake[key]):
            err("lake", f"{key} must be null or a number, got {lake[key]!r}")
    if lake.get("status") not in ("normal", "above_normal", "high"):
        err("lake", f"bad status {lake.get('status')!r}")
    if lake.get("trend") not in (None, "rising", "falling", "steady"):
        err("lake", f"bad trend {lake.get('trend')!r}")
    if not isinstance(lake.get("stale"), bool):
        err("lake", "stale must be a bool")
    levels = lake.get("levels") or {}
    for key in ("winter_pool_ft", "summer_pool_ft", "flood_threat_ft"):
        if not is_num(levels.get(key)):
            err("lake", f"levels.{key} must be a number")
    try:
        datetime.fromisoformat(lake["observed_at"].replace("Z", "+00:00"))
    except (KeyError, ValueError, AttributeError) as e:
        err("lake", f"observed_at missing or not ISO 8601 ({e})")
    if not errors:
        print(f"lake: {lake.get('elevation_ft')} ft, {lake.get('status')}, {lake.get('trend')}")


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT
    data = json.loads(path.read_text())

    try:
        gen = datetime.fromisoformat(data["generated_at"].replace("Z", "+00:00"))
        print(f"generated_at {gen.isoformat()}")
    except (KeyError, ValueError, AttributeError) as e:
        err("root", f"generated_at missing or not ISO 8601 ({e})")

    if "lake" not in data:
        err("root", "missing 'lake' (use null when unavailable)")
    else:
        check_lake(data["lake"])

    trails = data.get("trails")
    if not isinstance(trails, dict) or set(trails) != set(TRAILS):
        err("root", f"trails keys must be {list(TRAILS)}, got {list(trails or {})}")
        trails = trails or {}

    for key in TRAILS:
        trail = trails.get(key)
        if not isinstance(trail, dict):
            continue
        if not trail.get("trail_name"):
            err(key, "trail_name is empty")
        if "recent_report" not in trail:
            err(key, "missing 'recent_report'")
        days = trail.get("days")
        if not isinstance(days, list) or len(days) < MIN_DAYS:
            err(key, f"days must have at least {MIN_DAYS} entries, got {len(days or [])}")
            continue
        try:
            dates = [date.fromisoformat(d["date"]) for d in days]
            for a, b in zip(dates, dates[1:]):
                if b - a != timedelta(days=1):
                    err(key, f"dates not consecutive: {a} -> {b}")
        except (KeyError, ValueError) as e:
            err(key, f"bad date ({e})")
        for d in days:
            check_day(f"{key} {d.get('date')}", d)
        print(f"{key}: {len(days)} days, scores "
              + " ".join(f"{d['score']:.2f}" for d in days if is_prob(d.get("score"))))

    if errors:
        print(f"\nFAIL: {len(errors)} problem(s) in {path}")
        for e in errors[:50]:
            print(f"  - {e}")
        sys.exit(1)
    print(f"\nOK: {path} shape is valid")


if __name__ == "__main__":
    main()
