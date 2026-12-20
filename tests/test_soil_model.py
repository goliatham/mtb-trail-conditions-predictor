"""Soil model inputs and scoring (src/soil_model.py, predict.predict_soil_slots).

Run: python tests/test_soil_model.py   (or pytest)
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import joblib  # noqa: E402

from predict import predict_soil_slots  # noqa: E402
from soil_model import SOIL_FEATURE_COLUMNS, SOIL_MODEL_PATH, build_soil_features, freeze_features, slot_soil  # noqa: E402

DAY = "2026-12-20"


def _hours(temps):
    return [{"hour": h, "precip_mm": 0.0, "temp_c": t} for h, t in enumerate(temps)]


# Night at -3 C until 08:00, then above 0 C.
TODAY = _hours([-3.0] * 9 + [1.0] * 15)
YESTERDAY = _hours([2.0] * 20 + [-1.0] * 4)
SOIL = {DAY: {str(h): {"sm_0_1": 0.30, "sm_1_3": 0.33, "sm_3_9": 0.35, "st_0": -1.0, "st_6": 0.5}
              for h in range(24)}}


def test_freeze_features():
    f = freeze_features(TODAY, 7, [YESTERDAY])
    assert f["temp_at_slot_c"] == -3.0
    assert f["frozen_hours_12h"] == 11          # 19:00-06:00: 4 h at -1 C + 7 h at -3 C, 1 h at +2 C
    assert f["hours_above0_since_freeze"] == 0
    assert f["min_temp_12h_c"] == -3.0
    f = freeze_features(TODAY, 11, [YESTERDAY])
    assert f["hours_above0_since_freeze"] == 3  # 09, 10, 11


def test_slot_soil_uses_slot_hour_and_layer_weights():
    s = slot_soil(SOIL, DAY, 15)
    assert abs(s["slot_soil_moisture_0_9cm"] - (0.30 + 2 * 0.33 + 4 * 0.35) / 7) < 1e-9
    assert s["slot_soil_temp_0cm"] == -1.0


def test_missing_input_gives_none():
    assert slot_soil(SOIL, "2026-12-21", 7) is None
    gap = {DAY: {"7": {**SOIL[DAY]["7"], "st_0": None}}}
    assert slot_soil(gap, DAY, 7) is None
    assert freeze_features([], 7, []) is None
    assert build_soil_features(SOIL, DAY, 7, [], []) is None


def test_predict_soil_slots():
    model = joblib.load(SOIL_MODEL_PATH)
    assert list(model.feature_names_in_) == SOIL_FEATURE_COLUMNS
    out = predict_soil_slots(model, SOIL, DAY, TODAY, [YESTERDAY])
    assert len(out) == 4
    for score, inputs in out:
        assert 0.0 <= score <= 1.0
        assert set(inputs) == {"moisture_0_9cm", "soil_temp_0cm", "frozen_hours_12h", "hours_above0_since_freeze"}
    assert predict_soil_slots(model, {}, DAY, TODAY, [YESTERDAY]) == [(None, None)] * 4
    assert predict_soil_slots(None, SOIL, DAY, TODAY, [YESTERDAY]) == [(None, None)] * 4


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
