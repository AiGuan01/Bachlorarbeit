"""Daily valuation snapshot (Section 4.1.2), run every evening after the extraction.

    python -m src.snapshot             # snapshot for today's query date (New York time)
    python -m src.snapshot --date D    # for testing only

Yahoo Finance only provides the CURRENT market capitalisation, P/E ratios, EPS and
shares outstanding, so these values are stored every day for every company that the
answers of that day refer to: the panel, the Q1 recommendations and the companies
in the extracted numerical claims. They are the reference values for checking such
statements (Financial Accuracy, Section 4.3.1.3). A missed day cannot be filled later.
"""
from __future__ import annotations

import argparse
import datetime as dt

import pandas as pd

from src import marketdata
from src.common import PROCESSED, ensure_dirs, load_config, read_jsonl, today_new_york, utc_now_iso

OUT = PROCESSED / "snapshots.csv"


def tickers_for(day: str, cfg: dict) -> list[str]:
    tickers = {p["ticker"] for p in cfg["panel"]}
    for e in read_jsonl(PROCESSED / "extractions.jsonl"):
        if e["date"] != day:
            continue
        tickers |= set(e.get("tickers") or [])
        tickers |= {str(c.get("ticker")).upper() for c in e.get("claims") or [] if c.get("ticker")}
    return sorted(t for t in tickers if t and t != "NONE")


def run(day: dt.date) -> None:
    cfg = load_config()
    ensure_dirs()
    d = day.isoformat()
    done = set()
    if OUT.exists():
        old = pd.read_csv(OUT)
        done = set(old.loc[old["date"] == d, "ticker"])
    cols = ["date", "ticker", "retrieved_utc", *marketdata.SNAPSHOT_FIELDS, "error"]
    rows = []
    for t in tickers_for(d, cfg):
        if t in done:
            continue
        row = {"date": d, "ticker": t, "retrieved_utc": utc_now_iso(), "error": None}
        try:
            row.update(marketdata.ticker_info(t))
        except Exception as e:  # noqa: BLE001
            row["error"] = str(e)[:200]
        rows.append(row)
    if rows:   # fixed column order, so that appended rows always line up
        pd.DataFrame(rows).reindex(columns=cols).to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
    print(f"Snapshot {d}: {len(rows)} tickers added.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date")
    a = ap.parse_args()
    run(dt.date.fromisoformat(a.date) if a.date else today_new_york())
