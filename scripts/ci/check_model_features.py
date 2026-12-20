"""CI only: check that the committed models match the feature columns in features.py.

A feature change in src/features.py without a retrain makes predict.py fail
or give wrong scores. This check finds that before merge.
"""
import sys
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from features import INTRADAY_FEATURE_COLUMNS  # noqa: E402
from soil_model import SOIL_FEATURE_COLUMNS, SOIL_MODEL_PATH  # noqa: E402

MODELS = [
    (ROOT / "model" / "model_intraday_nbm.joblib", INTRADAY_FEATURE_COLUMNS),
    (ROOT / "model" / "model_intraday_ensemble.joblib", INTRADAY_FEATURE_COLUMNS),
    (SOIL_MODEL_PATH, SOIL_FEATURE_COLUMNS),
]


def main():
    errors = []
    for path, columns in MODELS:
        if not path.exists():
            errors.append(f"{path.name}: file is missing")
            continue
        model = joblib.load(path)
        names = list(getattr(model, "feature_names_in_", []))
        if names != columns:
            missing = sorted(set(columns) - set(names))
            extra = sorted(set(names) - set(columns))
            errors.append(f"{path.name}: features do not match the code "
                          f"(missing {missing}, extra {extra}, order differs: "
                          f"{not missing and not extra})")
        else:
            print(f"OK  {path.name}: {len(names)} features")
    if errors:
        print("\n".join(["FAIL"] + errors + [
            "Retrain with src/train.py --source nbm and --source ensemble (and src/train_soil.py "
            "for model_soil.joblib), and commit model/."]))
        sys.exit(1)


if __name__ == "__main__":
    main()
