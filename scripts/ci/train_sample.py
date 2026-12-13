"""CI only: train all three intraday models on a small, fixed sample of labels.

The sample is taken from labels whose 14-day history is already in the IFS
weather cache, so the run makes no weather API calls. train.py is imported
unchanged; only its label and feedback loaders are replaced.

Usage:
    python scripts/ci/train_sample.py [--labels 60] [--feedback 120]
"""
import argparse
import json
import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import train  # noqa: E402


def _even_sample(items, n):
    if len(items) <= n:
        return list(items)
    step = len(items) / n
    return [items[int(i * step)] for i in range(n)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", type=int, default=60)
    parser.add_argument("--feedback", type=int, default=120)
    args = parser.parse_args()

    cache = json.loads(train.WEATHER_CACHE_PATH.read_text())
    cached = sorted(cache.get("hf_daily", {}))
    if not cached:
        sys.exit("IFS weather cache is empty")
    first_ok = (date.fromisoformat(cached[0]) + timedelta(days=train.HISTORY_DAYS)).isoformat()
    last_ok = cached[-1]

    def in_cache(d):
        return bool(d) and first_ok <= d <= last_ok

    labels = sorted((r for r in train.load_labels() if in_cache(r["date"])),
                    key=lambda r: (r["date"], r["trail_key"]))
    feedback = sorted((f for f in train.load_feedback() if in_cache(f.get("date"))),
                      key=lambda f: (f["date"], f.get("trail_id", 0), f.get("hour", 0)))

    label_sample = _even_sample(labels, args.labels)
    feedback_sample = _even_sample(feedback, args.feedback)
    print(f"Sample: {len(label_sample)}/{len(labels)} labels, "
          f"{len(feedback_sample)}/{len(feedback)} feedback votes, "
          f"dates {first_ok} -> {last_ok}")

    train.load_labels = lambda: label_sample
    train.load_feedback = lambda: feedback_sample

    for source in ("ifs", "nbm", "ensemble"):
        print(f"\n===== train --source {source} (sample) =====")
        sys.argv = ["train.py", "--source", source]
        train.main()

    for path in (train.INTRADAY_MODEL_PATH,
                 train.INTRADAY_MODEL_PATH.parent / "model_intraday_nbm.joblib",
                 train.INTRADAY_MODEL_PATH.parent / "model_intraday_ensemble.joblib"):
        if not path.exists():
            sys.exit(f"Model not written: {path}")


if __name__ == "__main__":
    main()
