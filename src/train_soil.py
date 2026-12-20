"""Train the soil model (see src/soil_model.py).

Uses the same labels and weights as train.py: MTBProject reports (4 slots per
report, morning slots down-weighted) and rider votes (weight 3). Air
temperature comes from the NBM cache; soil from data/soil_hourly_ifs.json.

Run: python src/train_soil.py   (after fetch_alt_weather.py)
"""

import csv
import json
from datetime import date, timedelta
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import TIME_SLOTS
from soil_model import SOIL_FEATURE_COLUMNS, SOIL_MODEL_PATH, build_soil_features, extend_soil_cache

ROOT = Path(__file__).parent.parent
LABELS_PATH = ROOT / "data" / "mtb_scrape_raw.csv"
FEEDBACK_PATH = ROOT / "data" / "user_feedback.json"
NBM_CACHE = ROOT / "data" / "weather_cache_nbm.json"

MORNING_SLOT_WEIGHT_MULT = 0.2   # same as train.py
MORNING_SLOTS = {7, 11}
VOTE_WEIGHT = 3.0


def _prev_hourly(d: date, hourly_by_date: dict) -> list:
    return [h for i in range(1, 8) if (h := hourly_by_date.get((d - timedelta(days=i)).isoformat()))]


def build_rows():
    with open(NBM_CACHE) as f:
        nbm_hourly = json.load(f)["hf_hourly"]
    with open(LABELS_PATH, newline="", encoding="utf-8") as f:
        labels = list(csv.DictReader(f))
    feedback = json.load(open(FEEDBACK_PATH)) if FEEDBACK_PATH.exists() else []

    dates = [r["date"] for r in labels if r.get("date")] + [v["date"] for v in feedback if v.get("date")]
    soil = extend_soil_cache(date.fromisoformat(min(dates)), date.fromisoformat(max(dates)))

    rows, y, w = [], [], []
    skipped = 0

    def add(day: str, hour: int, good: int, weight: float):
        nonlocal skipped
        d = date.fromisoformat(day)
        hourly = nbm_hourly.get(day)
        feats = build_soil_features(soil, day, hour, hourly or [], _prev_hourly(d, nbm_hourly)) if hourly else None
        if feats is None:
            skipped += 1
            return
        rows.append([feats[c] for c in SOIL_FEATURE_COLUMNS])
        y.append(good)
        w.append(weight)

    for rec in labels:
        try:
            date.fromisoformat(rec["date"])
        except ValueError:
            continue
        good = 1 if int(rec["label"]) in (1, 2) else 0   # train.py: minor issues count as rideable
        base = 1.0 if rec["trusted"] == "True" else 0.4
        for hour in TIME_SLOTS:
            add(rec["date"], hour, good,
                base * (MORNING_SLOT_WEIGHT_MULT if hour in MORNING_SLOTS else 1.0))

    for v in feedback:
        if v.get("vote") not in (1, -1) or not v.get("date"):
            continue
        add(v["date"], int(v["hour"]), 1 if v["vote"] == 1 else 0, VOTE_WEIGHT)

    print(f"Soil model rows: {len(rows)} (skipped {skipped} without soil or NBM air temp)")
    return pd.DataFrame(rows, columns=SOIL_FEATURE_COLUMNS), pd.Series(y), pd.Series(w)


def main():
    X, y, w = build_rows()
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000))
    model.fit(X, y, logisticregression__sample_weight=w)
    coefs = model.named_steps["logisticregression"].coef_[0]
    print("Coefficients (per 1 std; + means better riding):")
    for c, v in sorted(zip(SOIL_FEATURE_COLUMNS, coefs), key=lambda t: -abs(t[1])):
        print(f"  {c}: {v:+.3f}")
    SOIL_MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, SOIL_MODEL_PATH)
    print(f"Saved -> {SOIL_MODEL_PATH}")

    from train import write_feature_importances
    write_feature_importances()


if __name__ == "__main__":
    main()
