"""Dates for MTBProject condition reports.

MTBProject shows a recent report by its age ("17 hours ago", "2 days ago") and
an older report by its date ("Jun 1, 2024"). The age is rounded down, so
"2 days ago" means 48 to 72 hours ago and can be one of two calendar dates.
Dates are in Ohio time, the same as the weather data and the votes.
"""

import re
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

LOCAL_TZ = ZoneInfo("America/New_York")

_DATE_RE = re.compile(
    r"\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+(\d{1,2}),?\s+(\d{4})")
_AGE_RE = re.compile(r"\b(\d+)\s+(minute|hour|day)s?\s+ago\b")
_AGE_PREFIX_RE = re.compile(r"^\s*\d+\s+(?:minute|hour|day)s?\s+ago\b\s*:?\s*")


def parse_report_age(text: str):
    """Return (count, unit) if the report shows an age, or None if it shows a date."""
    age, day = _AGE_RE.search(text), _DATE_RE.search(text)
    # The header comes before the rider's comment, so the first match is the header.
    if not age or (day and day.start() < age.start()):
        return None
    return int(age.group(1)), age.group(2)


def report_dates(text: str, now: datetime = None):
    """Return (best, earliest, latest) ISO dates for a report, or None."""
    age = parse_report_age(text)
    if age is None:
        m = _DATE_RE.search(text)
        if not m:
            return None
        try:
            d = datetime.strptime(" ".join(m.groups()), "%b %d %Y").date().isoformat()
        except ValueError:
            return None
        return d, d, d

    now = now or datetime.now(timezone.utc)
    count, unit = age
    step = timedelta(**{unit + "s": 1})
    newest = now - count * step

    def local(t):
        return t.astimezone(LOCAL_TZ).date().isoformat()

    return local(newest - step / 2), local(newest - step), local(newest)


def strip_age(comment: str) -> str:
    """Remove the leading "17 hours ago:" from a comment. It is wrong an hour later."""
    return _AGE_PREFIX_RE.sub("", comment or "").strip()


def stored_date(rows, trail_key: str, report: dict, earliest: str, latest: str):
    """Return the date under which this same report is already saved, or None.

    The same report has the same trail, rider, color and comment, and a saved
    date that its age allows. The earliest match wins: the first sighting has
    the most exact age.
    """
    def ident(r):
        return r["color"], r.get("username", ""), " ".join(strip_age(r.get("comment", "")).split())

    dates = [r["date"] for r in rows
             if r["trail_key"] == trail_key and earliest <= r["date"] <= latest
             and ident(r) == ident(report)]
    return min(dates, default=None)
