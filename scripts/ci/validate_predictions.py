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
MODEL_KEYS = {"nbm", "ensemble"}
SCORE_KEYS = MODEL_KEYS | {"soil"}      # "soil" = soil model (src/soil_model.py), the headline score
SOIL_INPUT_KEYS = {"moisture_0_9cm", "soil_temp_0cm", "frozen_hours_12h", "hours_above0_since_freeze"}
PRIMARY_MODELS = SCORE_KEYS              # soil; nbm or ensemble when the Soil model has no score
WEATHER_MODELS = MODEL_KEYS              # ensemble; nbm only when the Ensemble model cannot run

errors = []


def err(where, msg):
    errors.append(f"{where}: {msg}")


def is_prob(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and 0.0 <= v <= 1.0


def check_scores(where, scores):
    if not isinstance(scores, dict) or set(scores) != SCORE_KEYS:
        err(where, f"model_scores keys must be {sorted(SCORE_KEYS)}, got {scores!r}")
        return
    for k in sorted(SCORE_KEYS):
        if scores[k] is not None and not is_prob(scores[k]):
            err(where, f"model_scores.{k} must be null or in [0, 1], got {scores[k]!r}")
    if all(scores[k] is None for k in MODEL_KEYS):
        err(where, "model_scores has no score")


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
    si = slot.get("soil_inputs", "absent")
    if si == "absent":
        err(where, "missing 'soil_inputs' (null when the soil model has no score)")
    elif si is not None and (not isinstance(si, dict) or set(si) != SOIL_INPUT_KEYS):
        err(where, f"soil_inputs keys must be {sorted(SOIL_INPUT_KEYS)}")
    elif "model_scores" in slot and isinstance(slot["model_scores"], dict) \
            and (si is None) != (slot["model_scores"].get("soil") is None):
        err(where, "soil_inputs must be null exactly when model_scores.soil is null")


def check_day(where, day):
    for key in ("date", "day_name", "signal", "forecast_precip_mm", "signals",
                "features", "score", "slots", "model_scores"):
        if key not in day:
            err(where, f"missing '{key}'")
    if not is_prob(day.get("score")):
        err(where, f"score must be in [0, 1], got {day.get('score')!r}")
    sig = day.get("signals") or {}
    for flag in ("soil_temp_defaulted", "air_temp_defaulted", "soil_model_missing"):
        if flag not in sig or not isinstance(sig[flag], bool):
            err(where, f"signals.{flag} must be true or false, got {sig.get(flag)!r}")
    primary = sig.get("primary_model")
    if primary not in PRIMARY_MODELS:
        err(where, f"signals.primary_model must be one of {sorted(PRIMARY_MODELS)}, got {primary!r}")
    elif isinstance(day.get("model_scores"), dict) and day["model_scores"].get(primary) != day.get("score"):
        err(where, f"score must equal model_scores.{primary}")
    if sig.get("weather_model") not in WEATHER_MODELS:
        err(where, f"signals.weather_model must be one of {sorted(WEATHER_MODELS)}, "
                   f"got {sig.get('weather_model')!r}")
    if primary != "soil" and isinstance(day.get("model_scores"), dict) \
            and day["model_scores"].get("soil") is not None:
        err(where, "primary_model must be soil when model_scores.soil has a value")
    if isinstance(day.get("slots"), list) and primary in SCORE_KEYS:
        for s in day["slots"]:
            if isinstance(s.get("model_scores"), dict) and s["model_scores"].get(primary) != s.get("score"):
                err(where, f"slot {s.get('slot')} score must equal model_scores.{primary}")
    ms = day.get("model_signals")
    if not isinstance(ms, dict) or set(ms) != MODEL_KEYS:
        err(where, f"model_signals keys must be {sorted(MODEL_KEYS)}")
    gap = sig.get("creek_carried_forward_days")
    if not isinstance(gap, int) or isinstance(gap, bool) or gap < -1:
        err(where, f"signals.creek_carried_forward_days must be an int >= -1, got {gap!r}")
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


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT
    data = json.loads(path.read_text())

    try:
        gen = datetime.fromisoformat(data["generated_at"].replace("Z", "+00:00"))
        print(f"generated_at {gen.isoformat()}")
    except (KeyError, ValueError, AttributeError) as e:
        err("root", f"generated_at missing or not ISO 8601 ({e})")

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
