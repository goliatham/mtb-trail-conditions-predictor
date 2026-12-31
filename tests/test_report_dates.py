"""One MTBProject report must be saved once, under the date it was posted.

Bug (2026-12-27): "17 hours ago" was saved with the run date. The P2 red
report of Dec 26 was saved for Dec 27, then again for Dec 26. The weekly
scrape also dropped every report that showed an age, so its exact date was lost.

Run: python tests/test_report_dates.py   (or pytest)
"""

import csv
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import predict  # noqa: E402
from report_dates import parse_report_age, report_dates, strip_age  # noqa: E402
from scraper import parse_conditions  # noqa: E402

BODY = "Muddy - About 85% rideable."


def _utc(day, hour, minute=55, month=12, year=2026):
    return datetime(year, month, day, hour, minute, tzinfo=timezone.utc)


def _html(age, body=BODY, color="red", user="darren-z"):
    return (f'<div class="mb-1"><img class="condition" src="/img/{color}.svg"> Bad / Closed '
            f'{age}: {body} — <a href="https://www.mtbproject.com/user/1/{user}">x</a></div>')


def _report(age, now, body=BODY, color="red", user="darren-z"):
    text = f"{age}: {body}"
    return {"date": report_dates(text, now)[0], "label": 0, "color": color,
            "username": user, "trusted": False, "comment": text}


def _save_all(sightings):
    """Run append_to_training for each (age, now, kwargs) on an empty CSV."""
    old = predict.DATA_PATH
    with tempfile.TemporaryDirectory() as tmp:
        predict.DATA_PATH = Path(tmp) / "labels.csv"
        predict.DATA_PATH.write_text(",".join(predict.TRAINING_FIELDNAMES) + "\n")
        try:
            for age, now, kw in sightings:
                predict.append_to_training("phase2", 1, _report(age, now, **kw), now)
            with open(predict.DATA_PATH, newline="") as f:
                return list(csv.DictReader(f))
        finally:
            predict.DATA_PATH = old


def test_hours_are_subtracted():
    # 7:55 AM Dec 27 in Ohio, minus 17 hours, is Dec 26.
    assert report_dates("17 hours ago: Muddy", _utc(27, 12))[0] == "2026-12-26"
    assert report_dates("2 hours ago: Snowy", _utc(31, 16))[0] == "2026-12-31"


def test_ohio_date_not_utc_date():
    # 02:00 UTC on Dec 28 is 9 PM on Dec 27 in Ohio.
    assert report_dates("5 minutes ago: Dry", _utc(28, 2, 0))[0] == "2026-12-27"


def test_absolute_date_wins_over_comment_words():
    text = "Jun 1, 2024: rained 2 hours ago"
    assert report_dates(text, _utc(27, 12)) == ("2024-06-01",) * 3
    assert parse_report_age(text) is None
    assert parse_report_age("3 days ago: closed since Dec 20, 2026") == (3, "day")
    assert report_dates("no date here") is None


def test_strip_age_only_removes_the_prefix():
    assert strip_age("1 day ago: Muddy, rained 2 days ago") == "Muddy, rained 2 days ago"


def test_real_sightings_are_saved_once():
    # The ages that the real runs saw for the P2 red report.
    seen = [("1 hour ago", _utc(26, 20)), ("9 hours ago", _utc(27, 5, 8)),
            ("17 hours ago", _utc(27, 12)), ("21 hours ago", _utc(27, 16)),
            ("1 day ago", _utc(27, 20)), ("1 day ago", _utc(28, 5, 6)),
            ("1 day ago", _utc(28, 16)), ("2 days ago", _utc(28, 20)),
            ("2 days ago", _utc(29, 5, 6)), ("4 days ago", _utc(31, 16))]
    rows = _save_all([(a, n, {}) for a, n in seen])
    assert [(r["date"], r["comment"]) for r in rows] == [("2026-12-26", BODY)], rows


def test_new_report_with_same_words_is_saved():
    rows = _save_all([("1 hour ago", _utc(26, 20), {}), ("1 hour ago", _utc(27, 20), {})])
    assert [r["date"] for r in rows] == ["2026-12-26", "2026-12-27"]


def test_other_rider_next_day_is_saved():
    rows = _save_all([("1 hour ago", _utc(26, 20), {}),
                      ("1 hour ago", _utc(27, 20), {"user": "tim-b"})])
    assert len(rows) == 2


def test_weekly_scrape_keeps_the_saved_date():
    # Sunday Jan 3, 8 AM: a report from Dec 31, 10 AM shows "2 days ago".
    now = _utc(3, 13, 0, month=1, year=2027)
    saved = [{"date": d, "trail_key": "phase2", "color": "red", "username": "darren-z",
              "comment": c + BODY} for d, c in (("2027-01-01", "15 hours ago: "),
                                                ("2026-12-31", "2 hours ago: "))]
    recs = parse_conditions(_html("2 days ago"), "phase2", saved, now)
    assert [(r["date"], r["comment"]) for r in recs] == [("2026-12-31", BODY)], recs


def test_weekly_scrape_keeps_a_report_with_no_saved_copy():
    recs = parse_conditions(_html("17 hours ago") + _html("Jun 1, 2024"), "phase2", [], _utc(27, 12))
    assert [r["date"] for r in recs] == ["2026-12-26", "2024-06-01"], recs


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok {name}")
