"""Test whether the creek gauge features add value. Writes nothing.

Builds the same training rows as src/train.py for one weather source (see
scripts/eval_lake_feature.py) and compares out-of-sample Brier score, log
loss and AUC with and without the creek gauge features. Folds are blocks of
whole dates, so slots of one day never sit in both train and test.

Usage:
    python scripts/eval_creek_feature.py [ifs|nbm|ensemble] ...
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_lake_feature import FOLDS, VOTE_WEIGHT, build_rows  # noqa: E402

CREEK = ["creek_peak_1d_ft", "creek_peak_7d_ft", "creek_peak_14d_ft"]


def evaluate(source, seeds=(42, 7, 123)):
    X, y, w, d = build_rows(source)
    allc = list(X.columns)
    variants = {
        "current (all 3 creek)": allc,
        "no creek": [c for c in allc if c not in CREEK],
        "no creek_1d": [c for c in allc if c != "creek_peak_1d_ft"],
        # What forecast days 2-7 see today: creek_peak_1d forced to 0.0
        "current, 1d=0 at test": allc,
    }
    yb = (y == 2).astype(int)
    vote = w == VOTE_WEIGHT
    blocks = np.array_split(np.array(sorted(set(d))), FOLDS)
    nz = (X["creek_peak_1d_ft"] > 0).mean()
    print(f"\n== {source}: {len(X)} rows, {vote.sum()} vote rows, {len(set(d[vote]))} vote dates, "
          f"{len(set(d))} dates ({min(d)} to {max(d)}), creek_1d>0 in {nz:.0%} of rows")
    print(f"{'variant':24s} {'Brier':>7s} {'logloss':>8s} {'AUC':>6s} | {'vote Brier':>10s} {'vote AUC':>8s}")
    for name, cols in variants.items():
        res = []
        for seed in seeds:
            p = np.zeros(len(X))
            for b in blocks:
                te = np.isin(d, b)
                m = GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.1,
                                               random_state=seed, subsample=1.0)
                m.fit(X.loc[~te, cols], y[~te], sample_weight=w[~te])
                Xt = X.loc[te, cols].copy()
                if name.endswith("at test"):
                    Xt["creek_peak_1d_ft"] = 0.0
                p[te] = m.predict_proba(Xt)[:, list(m.classes_).index(2)]
            pc = np.clip(p, 1e-4, 1 - 1e-4)
            res.append((brier_score_loss(yb, p, sample_weight=w), log_loss(yb, pc, sample_weight=w),
                        roc_auc_score(yb, p, sample_weight=w), brier_score_loss(yb[vote], p[vote]),
                        roc_auc_score(yb[vote], p[vote])))
        r = np.mean(res, axis=0)
        print(f"{name:24s} {r[0]:7.4f} {r[1]:8.4f} {r[2]:6.3f} | {r[3]:10.4f} {r[4]:8.3f}")


if __name__ == "__main__":
    for src in sys.argv[1:] or ["ifs", "nbm", "ensemble"]:
        evaluate(src)
