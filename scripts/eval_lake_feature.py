"""Test Alum Creek Lake level as a model feature candidate. Writes nothing.

Builds the same training rows as src/train.py for one weather source, adds
lake features from data/lake_level.json (USACE daily mean elevation), and
compares out-of-sample Brier score, log loss and AUC against the current
feature set. Folds are blocks of whole dates, so slots of one day never sit
in both train and test.

Lake features tested (all use only days BEFORE the predicted day):
  lake_elev_ft       yesterday's daily mean elevation
  lake_change_3d_ft  yesterday minus 3 days before that
  lake_change_7d_ft  yesterday minus 7 days before that
  lake_surge_ft      yesterday minus the minimum of the 30 days before

Usage:
    python scripts/eval_lake_feature.py [ifs|nbm|ensemble] ...

Notes:
  - Runs offline. If the weather cache misses dates, those labels are skipped
    (train.py would fetch them).
  - Feature snapshots are not used (IFS only), so IFS numbers differ a little
    from a real IFS training run. The comparison is still like for like.
"""
import json
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import train  # noqa: E402

LAKE_PATH = ROOT / "data" / "lake_level.json"
FOLDS = 6
VOTE_WEIGHT = 3.0  # train.py gives user votes this weight


def build_rows(source):
    """Run train.main() with model fitting and file writes stubbed out."""
    cap, dates = {}, []
    orig_build = train.build_intraday_features

    def rec_build(history, fday, *a, **k):
        dates.append(fday["date"])
        return orig_build(history, fday, *a, **k)

    class Capture:
        def __init__(self, **k):
            pass

        def fit(self, X, y, sample_weight=None):
            cap.update(X=X.copy(), y=y.values.copy(), w=sample_weight.values.copy())
            self.feature_importances_ = np.zeros(X.shape[1])

    train.build_intraday_features = rec_build
    train.GradientBoostingClassifier = Capture
    train.cross_val_score = lambda *a, **k: np.array([0.0])
    train.joblib.dump = lambda *a, **k: None
    train.get_historical_forecast = lambda *a, **k: ([], {})
    train.load_snapshots = lambda: {"intraday": {}}
    real_open = open

    def no_write_open(path, mode="r", *a, **k):  # keep the weather caches untouched
        if "w" in mode:
            return real_open("/dev/null", mode, *a, **k)
        return real_open(path, mode, *a, **k)

    train.open = no_write_open
    argv, sys.argv = sys.argv, ["train.py", "--source", source]
    try:
        train.main()
    finally:
        sys.argv = argv
        train.build_intraday_features = orig_build
    assert len(dates) == len(cap["X"])
    return cap["X"], cap["y"], cap["w"], np.array(dates)


def lake_features(dates):
    daily = json.loads(LAKE_PATH.read_text())["daily"]

    def mean(d):
        v = daily.get(d.isoformat())
        return v["mean"] if v else None

    out = {"lake_elev_ft": [], "lake_change_3d_ft": [], "lake_change_7d_ft": [], "lake_surge_ft": []}
    for ds in dates:
        t = date.fromisoformat(ds)
        y = mean(t - timedelta(days=1))
        d3, d7 = mean(t - timedelta(days=4)), mean(t - timedelta(days=8))
        prior = [v for i in range(2, 32) if (v := mean(t - timedelta(days=i))) is not None]
        out["lake_elev_ft"].append(y)
        out["lake_change_3d_ft"].append(y - d3 if y is not None and d3 is not None else None)
        out["lake_change_7d_ft"].append(y - d7 if y is not None and d7 is not None else None)
        out["lake_surge_ft"].append(y - min(prior) if y is not None and prior else None)
    return out


def evaluate(source):
    X, y, w, d = build_rows(source)
    lake = lake_features(d)
    for k, v in lake.items():
        X[k] = v
    missing = X[list(lake)].isna().any(axis=1).sum()
    if missing:
        print(f"Warning: {missing} rows have no lake data; they are dropped")
        keep = ~X[list(lake)].isna().any(axis=1).values
        X, y, w, d = X[keep], y[keep], w[keep], d[keep]

    base = [c for c in X.columns if c not in lake]
    variants = {
        "baseline": base,
        "+elev": base + ["lake_elev_ft"],
        "+changes 3d/7d": base + ["lake_change_3d_ft", "lake_change_7d_ft"],
        "+elev+changes": base + ["lake_elev_ft", "lake_change_3d_ft", "lake_change_7d_ft"],
        "+surge": base + ["lake_surge_ft"],
    }
    yb = (y == 2).astype(int)
    vote = w == VOTE_WEIGHT
    blocks = np.array_split(np.array(sorted(set(d))), FOLDS)
    print(f"\n== {source}: {len(X)} rows, {vote.sum()} vote rows, {len(set(d))} dates "
          f"({min(d)} to {max(d)}), {FOLDS} date-block folds")
    print(f"{'variant':16s} {'Brier':>7s} {'logloss':>8s} {'AUC':>6s} | {'vote Brier':>10s} {'vote AUC':>8s}")
    for name, cols in variants.items():
        p = np.zeros(len(X))
        for b in blocks:
            te = np.isin(d, b)
            m = GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.1,
                                           random_state=42)
            m.fit(X.loc[~te, cols], y[~te], sample_weight=w[~te])
            p[te] = m.predict_proba(X.loc[te, cols])[:, list(m.classes_).index(2)]
        pc = np.clip(p, 1e-4, 1 - 1e-4)
        print(f"{name:16s} {brier_score_loss(yb, p, sample_weight=w):7.4f} "
              f"{log_loss(yb, pc, sample_weight=w):8.4f} {roc_auc_score(yb, p, sample_weight=w):6.3f} | "
              f"{brier_score_loss(yb[vote], p[vote]):10.4f} {roc_auc_score(yb[vote], p[vote]):8.3f}")


if __name__ == "__main__":
    for src in sys.argv[1:] or ["ifs", "nbm", "ensemble"]:
        evaluate(src)
