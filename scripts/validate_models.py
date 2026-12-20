"""Weekly validation of the trail models (Soil = published score, NBM and Ensemble; IFS was removed in December 2026).

Part 1: Accuracy. Scores the predictions that the site published (the git
history of docs/predictions.json) against what riders reported:
  - user votes (Cloudflare KV, plus every copy of data/user_feedback.json in
    git history, because the worker keeps only the 500 newest votes).
    Votes are the primary ground truth: the owner votes only when he can
    confirm the actual trail conditions. The limits use votes only.
  - MTBProject condition reports (data/mtb_scrape_raw.csv), shown as a
    secondary table only.
For each model it gives sample count, accuracy, Brier score, AUC and bias.

Part 2: Data health. Checks the weather caches and the published predictions
for missing dates, null soil fields, default soil temperatures and stale data.

The script writes a Markdown report and a JSON summary. When a value goes past
a limit (see LIMITS), it sets breach=true in $GITHUB_OUTPUT. The workflow
.github/workflows/model-validation.yml then opens a GitHub issue.

It uses only the standard library, so it runs without `pip install`.

Usage:
  python scripts/validate_models.py
  python scripts/validate_models.py --votes-url https://mtcp-votes.mr-tony-82.workers.dev
  python scripts/validate_models.py --as-of 2026-12-14 --out-md report.md --out-json report.json
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import urllib.request
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
PRED_PATH = "docs/predictions.json"
FEEDBACK_PATH = "data/user_feedback.json"
LOCAL_TZ = ZoneInfo("America/New_York")

MODELS = ["soil", "ensemble", "nbm"]      # soil is the primary (published) score
PRIMARY = "soil"
# Slots are scored only where all these models have a value, so they are
# compared on the same samples. Soil scores start on 2026-12-20, so the Soil
# model is scored on its own slots and is not in this list.
PAIRED = ["ensemble", "nbm"]
SLOT_HOURS = {"7am": 7, "11am": 11, "3pm": 15, "7pm": 19}
REPORT_SLOT = "3pm"                       # MTBProject reports are mostly posted in the afternoon
SOIL_FIELDS = ["soil_moisture", "soil_moisture_deep",
               "soil_temp_0cm", "soil_temp_6cm", "soil_temp_18cm"]
SOIL_TEMP_FIELDS = ["soil_temp_0cm", "soil_temp_6cm", "soil_temp_18cm"]
# Fallback values that features.py has used when soil temp history is missing.
SOIL_TEMP_DEFAULTS = {10.0, 5.0}

# Limits. A breach of any limit opens an issue.
LIMITS = {
    "min_voted_days": 5,         # fewer voted days: metrics are reported, not judged.
                                 # Slots on one day are not independent, so count days.
    "primary_brier_max": 0.25,   # 0.25 = no better than always saying 50%
    "primary_accuracy_min": 0.60,
    "bias_abs_max": 0.25,        # |mean predicted - observed good rate|, any model
    "cache_max_age_days": 3,     # NBM/ensemble history must reach as_of - 3
    "predictions_max_age_hours": 30,
}


# ---------------------------------------------------------------------------
# Git helpers
# ---------------------------------------------------------------------------

def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, check=True,
                          capture_output=True, text=True).stdout


def git_versions(path, since):
    """Yield (sha, parsed JSON) for each commit since `since` that changed `path`."""
    shas = git("log", f"--since={since.isoformat()}", "--format=%H", "--", path).split()
    for sha in shas:
        try:
            yield sha, json.loads(git("show", f"{sha}:{path}"))
        except (subprocess.CalledProcessError, json.JSONDecodeError):
            continue


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------

def load_votes(votes_url, since):
    """Merge votes from the live worker, the working tree and git history."""
    sources = []
    notes = []
    if votes_url:
        try:
            req = urllib.request.Request(f"{votes_url.rstrip('/')}/votes?all=1",
                                         headers={"User-Agent": "mtcp-validation"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                live = json.load(resp)
            sources.append(live)
            notes.append(f"Live votes: {len(live)} from the worker.")
        except Exception as exc:  # network failure must not stop the report
            notes.append(f"Live votes: fetch failed ({exc}); used the copies in git only.")
    local = DATA / "user_feedback.json"
    if local.exists():
        sources.append(json.loads(local.read_text()))
    # Older copies hold votes that the worker has since trimmed away.
    for _, fb in git_versions(FEEDBACK_PATH, since - timedelta(days=60)):
        if isinstance(fb, list):
            sources.append(fb)

    seen = {}
    for votes in sources:
        for v in votes:
            if v.get("vote") not in (1, -1) or not v.get("date"):
                continue
            key = (v["date"], v.get("trail"), v.get("slot"), v.get("voted_at"))
            seen[key] = v
    notes.append(f"Unique votes after merge: {len(seen)}.")
    return list(seen.values()), notes


def build_labels(votes, start, end):
    """Return {(date, trail, slot): {"good": 0/1, "source": ...}} for start..end."""
    labels = {}

    # Votes: majority per slot; a tie is skipped.
    by_slot = defaultdict(list)
    for v in votes:
        if start.isoformat() <= v["date"] <= end.isoformat() and v.get("slot") in SLOT_HOURS:
            by_slot[(v["date"], v["trail"], v["slot"])].append(v["vote"])
    for key, vs in by_slot.items():
        s = sum(vs)
        if s != 0:
            labels[key] = {"good": 1 if s > 0 else 0, "source": "votes"}

    # MTBProject reports: label 1 (some mud) counts as rideable, as in train.py.
    reports = defaultdict(list)
    csv_path = DATA / "mtb_scrape_raw.csv"
    if csv_path.exists():
        with open(csv_path, newline="") as f:
            for r in csv.DictReader(f):
                d = r.get("date") or ""
                if start.isoformat() <= d <= end.isoformat() and r.get("label") not in (None, ""):
                    reports[(d, r["trail_key"])].append(1 if int(r["label"]) >= 1 else 0)
    for (d, trail), goods in reports.items():
        key = (d, trail, REPORT_SLOT)
        if key in labels:
            continue  # a vote for the same slot is more direct
        s = sum(goods) / len(goods)
        if s != 0.5:
            labels[key] = {"good": 1 if s > 0.5 else 0, "source": "reports"}
    return labels


# ---------------------------------------------------------------------------
# Published predictions
# ---------------------------------------------------------------------------

def parse_ts(s):
    dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def load_snapshots(since):
    """Return a list of (generated_at local datetime, predictions dict), oldest first."""
    snaps = {}
    for _, p in git_versions(PRED_PATH, since):
        if "generated_at" in p and "trails" in p:
            snaps[p["generated_at"]] = p
    work = ROOT / PRED_PATH
    if work.exists():
        p = json.loads(work.read_text())
        snaps.setdefault(p.get("generated_at"), p)
    out = [(parse_ts(k).astimezone(LOCAL_TZ), v) for k, v in snaps.items() if k]
    out.sort(key=lambda x: x[0])
    return out


def slot_scores(snapshot, d, trail, slot):
    """Return {model: score} for one slot in one snapshot, or None."""
    t = snapshot["trails"].get(trail)
    if not t:
        return None
    for day in t.get("days", []):
        if day.get("date") != d:
            continue
        for s in day.get("slots", []):
            if s.get("slot") == slot and s.get("model_scores"):
                return s["model_scores"]
    return None


def pick_snapshot(snaps, d, slot, horizon):
    """Pick the published snapshot that a rider would have seen.

    day_ahead: the last one published on the day before (local time).
    same_day:  the last one published on the day, before the slot hour.
    """
    target = date.fromisoformat(d)
    if horizon == "day_ahead":
        lo = datetime.combine(target - timedelta(days=1), datetime.min.time(), LOCAL_TZ)
        hi = datetime.combine(target, datetime.min.time(), LOCAL_TZ)
    else:
        lo = datetime.combine(target, datetime.min.time(), LOCAL_TZ)
        hi = lo + timedelta(hours=SLOT_HOURS[slot])
    best = None
    for ts, p in snaps:
        if lo <= ts < hi:
            best = p
    return best


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def auc(pairs):
    """Rank-based ROC AUC. pairs = [(score, label)]. None if one class only."""
    pos = [s for s, y in pairs if y == 1]
    neg = [s for s, y in pairs if y == 0]
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for n in neg:
            wins += 1.0 if p > n else 0.5 if p == n else 0.0
    return wins / (len(pos) * len(neg))


def metrics(pairs):
    n = len(pairs)
    if n == 0:
        return {"n": 0}
    acc = sum((s >= 0.5) == (y == 1) for s, y in pairs) / n
    brier = sum((s - y) ** 2 for s, y in pairs) / n
    mean_pred = sum(s for s, _ in pairs) / n
    obs = sum(y for _, y in pairs) / n
    a = auc(pairs)
    return {"n": n, "accuracy": round(acc, 3), "brier": round(brier, 3),
            "auc": None if a is None else round(a, 3),
            "mean_pred": round(mean_pred, 3), "observed_good": round(obs, 3),
            "bias": round(mean_pred - obs, 3)}


def score_window(labels, snaps, start, end, horizon, source=None):
    pairs = {m: [] for m in MODELS}
    days = {m: set() for m in MODELS}
    for (d, trail, slot), lab in labels.items():
        if not (start.isoformat() <= d <= end.isoformat()):
            continue
        if source and lab["source"] != source:
            continue
        snap = pick_snapshot(snaps, d, slot, horizon)
        if not snap:
            continue
        sc = slot_scores(snap, d, trail, slot)
        if not sc:
            continue
        # Score NBM and Ensemble only where both have a value, so they are
        # compared on the same samples. Soil is scored where it has a value.
        paired = all(sc.get(m) is not None for m in PAIRED)
        for m in MODELS:
            if (paired if m in PAIRED else sc.get(m) is not None):
                pairs[m].append((float(sc[m]), lab["good"]))
                days[m].add(d)
    out = {m: metrics(p) for m, p in pairs.items()}
    for m in MODELS:
        out[m]["days"] = len(days[m])
    return out


# ---------------------------------------------------------------------------
# Data health
# ---------------------------------------------------------------------------

def date_range(a, b):
    d = a
    while d <= b:
        yield d.isoformat()
        d += timedelta(days=1)


def check_section(name, section, start, end, require_until=None):
    """Check one daily cache section for gaps and null soil fields."""
    problems = []
    if not section:
        return [f"`{name}`: section is empty or missing."]
    dates = sorted(section)
    first, last = date.fromisoformat(dates[0]), date.fromisoformat(dates[-1])
    # Internal gaps (missing dates between the first and last cached date).
    missing = [d for d in date_range(max(first, start), min(last, end)) if d not in section]
    if missing:
        problems.append(f"`{name}`: {len(missing)} missing date(s) between "
                        f"{max(first, start)} and {min(last, end)}: {', '.join(missing[:8])}"
                        + (" ..." if len(missing) > 8 else ""))
    if require_until and last < require_until:
        problems.append(f"`{name}`: last date is {last}; it must reach {require_until}.")
    nulls = defaultdict(list)
    for d in date_range(start, end):
        entry = section.get(d)
        if not isinstance(entry, dict):
            continue
        for f in SOIL_FIELDS:
            if f in entry and entry[f] is None:
                nulls[f].append(d)
        if all(entry.get(f) in SOIL_TEMP_DEFAULTS for f in SOIL_TEMP_FIELDS):
            nulls["soil_temp_* = default value"].append(d)
    for f, ds in nulls.items():
        problems.append(f"`{name}`: `{f}` is null on {len(ds)} day(s), "
                        f"first {ds[0]}, last {ds[-1]}.")
    return problems


def check_caches(as_of):
    problems = []
    start = as_of - timedelta(days=30)

    def load(fn):
        p = DATA / fn
        return json.loads(p.read_text()) if p.exists() else None

    for fn in ("weather_cache_nbm.json", "weather_cache_ensemble.json"):
        c = load(fn)
        if c is None:
            problems.append(f"`{fn}` is missing.")
            continue
        # predict.py fetches the days after the cache end live; a short cache
        # means more API calls and a higher risk of a missing history day.
        problems += check_section(f"{fn} hf_daily", c.get("hf_daily"), start, as_of,
                                  require_until=as_of - timedelta(days=LIMITS["cache_max_age_days"]))
    return problems


def check_published(snaps, start, as_of, now_local):
    """Check the 'Today' entry of every snapshot in the window."""
    problems = []
    defaulted = set()
    null_feats = defaultdict(set)
    for ts, p in snaps:
        if not (start <= ts.date() <= as_of):
            continue
        for trail, t in p["trails"].items():
            days = t.get("days") or []
            if not days:
                continue
            day = days[0]
            sig = day.get("signals", {})
            feats = day.get("features", {})
            if sig.get("soil_temp_defaulted") or (
                    feats and all(feats.get(f) in SOIL_TEMP_DEFAULTS for f in SOIL_TEMP_FIELDS)):
                defaulted.add(day["date"])
            for k, v in feats.items():
                if v is None:
                    null_feats[k].add(day["date"])
    if defaulted:
        ds = sorted(defaulted)
        problems.append(f"Published predictions used the default soil temperature on "
                        f"{len(ds)} day(s): {', '.join(ds)}.")
    for k, ds in null_feats.items():
        ds = sorted(ds)
        problems.append(f"Published feature `{k}` was null on {len(ds)} day(s): {', '.join(ds)}.")
    if as_of != now_local.date():
        pass  # freshness applies only to a report for today
    elif snaps:
        age_h = (now_local - snaps[-1][0]).total_seconds() / 3600
        if age_h > LIMITS["predictions_max_age_hours"]:
            problems.append(f"Latest published predictions are {age_h:.0f} h old "
                            f"(limit {LIMITS['predictions_max_age_hours']} h).")
    else:
        problems.append("No published predictions found in git history.")
    return problems


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def label(m):
    return {"ensemble": "Ensemble", "soil": "Soil"}.get(m, m.upper())


def fmt(v):
    return "–" if v is None else f"{v:.3f}" if isinstance(v, float) else str(v)


def table(results):
    rows = ["| Model | Days | Slots | Accuracy | Brier | AUC | Mean predicted | Observed good | Bias |",
            "|---|---|---|---|---|---|---|---|---|"]
    for m in MODELS:
        r = results[m]
        rows.append(f"| {label(m)} | {r.get('days', 0)} | {r['n']} | "
                    f"{fmt(r.get('accuracy'))} | {fmt(r.get('brier'))} | {fmt(r.get('auc'))} | "
                    f"{fmt(r.get('mean_pred'))} | {fmt(r.get('observed_good'))} | {fmt(r.get('bias'))} |")
    return "\n".join(rows)


def judge(trend):
    """Return a list of limit breaches from the trend-window, day-ahead metrics."""
    out = []
    p = trend[PRIMARY]
    if p["n"] and p.get("days", 0) >= LIMITS["min_voted_days"]:
        if p["brier"] > LIMITS["primary_brier_max"]:
            out.append(f"{label(PRIMARY)} Brier score is {p['brier']:.3f} (limit {LIMITS['primary_brier_max']}).")
        if p["accuracy"] < LIMITS["primary_accuracy_min"]:
            out.append(f"{label(PRIMARY)} accuracy is {p['accuracy']:.3f} (limit {LIMITS['primary_accuracy_min']}).")
    for m in MODELS:
        r = trend[m]
        if r.get("days", 0) < LIMITS["min_voted_days"]:
            continue
        if r["n"] and abs(r["bias"]) > LIMITS["bias_abs_max"]:
            way = "too optimistic" if r["bias"] > 0 else "too pessimistic"
            out.append(f"{label(m)} is {way}: mean predicted {r['mean_pred']:.2f}, "
                       f"observed good rate {r['observed_good']:.2f} (limit ±{LIMITS['bias_abs_max']}).")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--as-of", help="Report date (local), default today in America/New_York")
    ap.add_argument("--days", type=int, default=7, help="Report window in days (default 7)")
    ap.add_argument("--trend-days", type=int, default=28,
                    help="Window for the limits, in days (default 28)")
    ap.add_argument("--votes-url", default=os.environ.get("VOTES_WORKER_URL"))
    ap.add_argument("--out-md", default="validation_report.md")
    ap.add_argument("--out-json", default="validation_report.json")
    args = ap.parse_args()

    now_local = datetime.now(LOCAL_TZ)
    as_of = date.fromisoformat(args.as_of) if args.as_of else now_local.date()
    end = as_of - timedelta(days=1)                       # last complete day
    week_start = as_of - timedelta(days=args.days)
    trend_start = as_of - timedelta(days=args.trend_days)

    votes, vote_notes = load_votes(args.votes_url, trend_start)
    labels = build_labels(votes, trend_start, end)
    snaps = load_snapshots(trend_start - timedelta(days=2))

    results = {}
    for name, s in (("week", week_start), ("trend", trend_start)):
        results[name] = {}
        for horizon in ("day_ahead", "same_day"):
            results[name][horizon] = score_window(labels, snaps, s, end, horizon)
        results[name]["day_ahead_votes"] = score_window(labels, snaps, s, end, "day_ahead", "votes")
        results[name]["same_day_votes"] = score_window(labels, snaps, s, end, "same_day", "votes")
        results[name]["day_ahead_reports"] = score_window(labels, snaps, s, end, "day_ahead", "reports")

    accuracy_breaches = judge(results["trend"]["day_ahead_votes"])
    health = check_caches(as_of) + check_published(snaps, week_start, as_of, now_local)
    breaches = accuracy_breaches + health

    n_votes = sum(1 for k, v in labels.items() if v["source"] == "votes")
    n_reports = sum(1 for k, v in labels.items() if v["source"] == "reports")

    md = []
    md.append(f"## Model validation, {week_start} to {end}\n")
    if breaches:
        md.append(f"**Result: {len(breaches)} limit breach(es). Examine the items below.**\n")
        md += [f"- {b}" for b in breaches]
    else:
        md.append("**Result: all limits OK.**")
    md.append("")
    trend_days_voted = results["trend"]["day_ahead_votes"][PRIMARY].get("days", 0)
    if trend_days_voted < LIMITS["min_voted_days"]:
        md.append(f"_Only {trend_days_voted} voted day(s) in the last {args.trend_days} days "
                  f"(minimum {LIMITS['min_voted_days']}). {label(PRIMARY)} accuracy limits were not judged._\n")
    md.append(f"### Votes, last {args.days} days (day-ahead prediction)\n")
    md.append(table(results["week"]["day_ahead_votes"]))
    md.append(f"\n### Votes, last {args.trend_days} days (day-ahead prediction; limits use this table)\n")
    md.append(table(results["trend"]["day_ahead_votes"]))
    md.append("\nSmall samples: one voted day gives up to 8 slots (2 trails x 4 slots), and the "
              "slots on one day move together. Read the Days column before the scores.\n")
    md.append(f"<details><summary>More tables ({args.trend_days} days)</summary>\n")
    md.append("Same-day prediction, votes only (last one published before the slot):\n")
    md.append(table(results["trend"]["same_day_votes"]))
    md.append(f"\nDay-ahead, MTBProject reports only ({REPORT_SLOT} slot; secondary, not judged):\n")
    md.append(table(results["trend"]["day_ahead_reports"]))
    md.append("\nDay-ahead, votes and reports together:\n")
    md.append(table(results["trend"]["day_ahead"]))
    md.append("\n</details>\n")
    md.append("### Data health\n")
    md += [f"- {h}" for h in health] if health else ["- No problems found."]
    md.append("\n### Method\n")
    md.append(f"- Labels ({args.trend_days} days): {n_votes} voted slots (majority vote per slot; votes are "
              "the ground truth and come from rides where the trail conditions were confirmed), "
              f"{n_reports} MTBProject report days (scored on the {REPORT_SLOT} slot; "
              "\"some mud\" counts as rideable, as in train.py).")
    md.append(f"- Predictions: {len(snaps)} published versions of `{PRED_PATH}` from git history. "
              "Day-ahead uses the last version published the day before. A score of 0.5 or more "
              "counts as \"rideable\" for accuracy.")
    md.append("- NBM and Ensemble are counted only on slots where both have a score, so they are "
              "compared on the same samples. Soil (the published score) is counted on the slots "
              "where it has a score; Soil scores start on 2026-12-20.")
    md += [f"- {n}" for n in vote_notes]
    md.append(f"- Limits: {json.dumps(LIMITS)}")
    report = "\n".join(md) + "\n"

    Path(args.out_md).write_text(report)
    Path(args.out_json).write_text(json.dumps({
        "as_of": as_of.isoformat(), "window": [week_start.isoformat(), end.isoformat()],
        "breach": bool(breaches), "breaches": breaches, "health": health,
        "results": results, "limits": LIMITS,
    }, indent=2))
    print(report)

    gh_out = os.environ.get("GITHUB_OUTPUT")
    if gh_out:
        with open(gh_out, "a") as f:
            f.write(f"breach={'true' if breaches else 'false'}\n")
            f.write(f"week_end={end.isoformat()}\n")
            f.write(f"breach_count={len(breaches)}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
