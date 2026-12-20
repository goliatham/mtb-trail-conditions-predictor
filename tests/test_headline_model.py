"""Headline score model choice (predict._headline_model, SCORE_ORDER).

Run: python tests/test_headline_model.py   (or pytest)
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from predict import SCORE_ORDER, _headline_model  # noqa: E402


def test_soil_is_first():
    assert SCORE_ORDER[0] == "soil"
    assert _headline_model({"soil": 0.2, "nbm": 0.6, "ensemble": 0.9}) == "soil"


def test_soil_zero_is_a_score():
    assert _headline_model({"soil": 0.0, "nbm": 0.6, "ensemble": 0.9}) == "soil"


def test_no_soil_uses_nbm():
    assert _headline_model({"soil": None, "nbm": 0.6, "ensemble": 0.9}) == "nbm"


def test_no_soil_no_nbm_uses_ensemble():
    assert _headline_model({"soil": None, "nbm": None, "ensemble": 0.9}) == "ensemble"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
