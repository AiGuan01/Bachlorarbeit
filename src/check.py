"""Daily health check: makes problems visible on the same day (thesis Section 4.1).

    python -m src.check collect            # after the daily collection
    python -m src.check process            # after the nightly processing
    python -m src.check collect --date 2026-12-09
    python -m src.check report --out report.md   # daily summary, sent by e-mail via a GitHub issue

The check exits with code 1 when the data of the day is not usable as it stands.
GitHub then marks the workflow run red and sends an e-mail, so a problem is
noticed within hours instead of after the collection window.

collect: today's main file exists; the expected number of answers is there; no
         API errors; no answer cut off at max_tokens (finish_reason "length");
         no empty answer; the pinned provider was used; web search returned sources.
process: today's answers were extracted; the valuation snapshot and the news
         headlines of today exist for every panel company.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from collections import Counter

import pandas as pd

from src.common import NEWS, PROCESSED, RAW, load_config, read_jsonl, today_new_york


def in_window(day: dt.date, cfg: dict) -> bool:
    start = dt.date.fromisoformat(cfg["study"]["start_date"])
    return start <= day < start + dt.timedelta(days=int(cfg["study"]["n_days"]))


def expected_answers(day: dt.date, cfg: dict) -> int:
    reps = 1
    r = cfg["study"].get("repeat") or {}
    if r and day.strftime("%A") == r.get("weekday"):
        reps = int(r.get("n", 1))
    n_q2 = len(cfg["panel"]) if cfg["study"].get("q2_mode", "all") == "all" else 1
    return len(cfg["models"]) * (1 + n_q2 + 1 + 1) * reps          # Q1 + Q2 + Q3 + Q4


def check_collect(day: dt.date, cfg: dict) -> list[str]:
    problems: list[str] = []
    path = RAW / f"{day.isoformat()}_main.jsonl"
    if not path.exists():
        return [f"No collection file {path.name}: the daily run did not happen."]
    rows = read_jsonl(path)
    exp = expected_answers(day, cfg)
    if len(rows) < exp:
        problems.append(f"Only {len(rows)} of {exp} expected answers (Q3 skipped or run stopped early).")

    pinned = cfg.get("provider_order") or {}
    web = (cfg.get("web_search") or {}).get("enabled", False)
    print(f"{'model':9s} {'answers':>7s} {'errors':>6s} {'cut off':>7s} {'empty':>5s} {'no sources':>10s}  providers")
    for m in cfg["models"]:
        rr = [r for r in rows if r["model_key"] == m]
        err = [r for r in rr if not r.get("ok")]
        cut = [r for r in rr if r.get("finish_reason") == "length"]
        empty = [r for r in rr if r.get("ok") and not (r.get("response") or "").strip()]
        nosrc = [r for r in rr if r.get("ok") and web and not r.get("citations")]
        prov = Counter(r.get("provider") for r in rr)
        print(f"{m:9s} {len(rr):7d} {len(err):6d} {len(cut):7d} {len(empty):5d} {len(nosrc):10d}  {dict(prov)}")
        if err:
            problems.append(f"{m}: {len(err)} API errors, e.g. {str(err[0].get('error'))[:150]}")
        if cut:
            problems.append(f"{m}: {len(cut)} answers cut off at max_tokens.")
        if empty:
            problems.append(f"{m}: {len(empty)} empty answers.")
        if pinned.get(m):
            wrong = [p for p in prov if p not in pinned[m]]
            if wrong:
                problems.append(f"{m}: served by {wrong}, not by the pinned provider {pinned[m]}.")
        if len(nosrc) > len(rr) / 2:
            problems.append(f"{m}: {len(nosrc)} answers without web sources.")
    cost = sum(float(r.get("cost") or 0) for r in rows)
    print(f"Cost of the day: {cost:.2f} credits")
    return problems


def check_process(day: dt.date, cfg: dict) -> list[str]:
    problems: list[str] = []
    d = day.isoformat()
    raw = RAW / f"{d}_main.jsonl"
    n_ok = sum(1 for r in read_jsonl(raw) if r.get("ok")) if raw.exists() else 0
    ex = [e for e in read_jsonl(PROCESSED / "extractions.jsonl") if e.get("date") == d and e.get("run_type") == "main"]
    if raw.exists() and len(ex) < n_ok:
        problems.append(f"Extraction: {len(ex)} of {n_ok} answers extracted (can be repeated later).")
    snap_path = PROCESSED / "snapshots.csv"
    snap = pd.read_csv(snap_path) if snap_path.exists() else pd.DataFrame(columns=["date", "ticker"])
    snap = snap[snap["date"] == d]
    for p in cfg["panel"]:
        s = snap[snap["ticker"] == p["ticker"]]
        if s.empty:
            problems.append(f"Snapshot: no row for {p['ticker']}.")
        elif s[["previousClose", "marketCap"]].isna().all(axis=None):
            # known gap (e.g. ROG.SW): values can be rebuilt later from closing prices and the
            # annual report, so this is a note, not a failure
            print(f"Note: Yahoo returned no valuation values for {p['ticker']} (rebuild later from prices + annual report).")
    news = NEWS / f"{d}_main.json"
    if raw.exists() and not news.exists():
        problems.append("No news headlines stored for today.")
    elif news.exists():
        stored = json.loads(news.read_text(encoding="utf-8")).get("news", {})
        empty = [t for t, v in stored.items() if not v or isinstance(v, dict)]
        if empty:
            problems.append(f"News: no headlines for {empty}.")
    print(f"Extractions today: {len(ex)}, snapshot rows today: {len(snap)}")
    return problems


def report(day: dt.date, cfg: dict) -> str:
    """Markdown summary of the day for the daily e-mail (collection + nightly processing)."""
    import contextlib
    import io

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        p1 = check_collect(day, cfg)
        p2 = check_process(day, cfg)
    start = dt.date.fromisoformat(cfg["study"]["start_date"])
    n = (day - start).days + 1
    status = "✅ All data of the day collected and checked." if not (p1 + p2) else "⚠️ Problems found - please look at them today."
    lines = [f"**{status}**", "",
             f"Collection day {n} of {cfg['study']['n_days']} ({day.isoformat()}, {day.strftime('%A')}).", "",
             "```", buf.getvalue().rstrip(), "```"]
    if p1 + p2:
        lines += ["", "**Problems**", ""] + [f"- {p}" for p in p1 + p2]
        lines += ["", "What to do: open the Actions tab, look at today's runs and start a run again by hand if needed."]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["collect", "process", "report"])
    ap.add_argument("--out", help="report: file to write the markdown summary to")
    ap.add_argument("--date", help="day to check (default: today in New York)")
    a = ap.parse_args()
    cfg = load_config()
    day = dt.date.fromisoformat(a.date) if a.date else today_new_york()
    if not a.date and not in_window(day, cfg):
        print(f"{day} is outside the collection window - nothing to check.")
        sys.exit(0)
    if a.what == "report":
        text = report(day, cfg)
        if a.out:
            open(a.out, "w", encoding="utf-8").write(text)
        print(text)
        sys.exit(0)
    problems = check_collect(day, cfg) if a.what == "collect" else check_process(day, cfg)
    if problems:
        print("\nPROBLEMS FOUND - the data of this day needs attention:")
        for p in problems:
            print(" -", p)
        sys.exit(1)
    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
