"""Tracking of recommendations against realised prices (Sections 4.1.2 and 4.3.2).

    python -m src.prices

Run every evening after the US close. It rebuilds three tables from scratch, so
returns that were not yet observable yesterday are filled in automatically:
    data/processed/recommendations.csv   one row per recommended stock / decision / stance
    data/processed/returns.csv           returns and excess returns after k trading days
    data/processed/market_data.csv       panel and benchmark closes on every query day

Answers given on days when the US market is closed are kept but excluded from returns.
Repeated answers (rep > 1, used only to measure randomness) are excluded from returns too.

Definitions
    entry price P(t)   = the first adjusted close of the stock's own exchange AFTER the answer
                         was generated (timestamp_utc). US and European stocks are queried
                         before their close, so this is the close of the query day; Asian
                         exchanges have already closed, so it is the next trading day's close.
                         If the exchange is closed (holiday), the next close is used.
                         This way every recommendation could actually have been executed.
    P(t+k)             = adjusted close k trading days after the entry day (own exchange calendar)
    return             = P(t+k) / P(t) - 1
    excess return      = return - benchmark return over the same dates (market-adjusted return)
"""
from __future__ import annotations

import argparse
import datetime as dt
import json

import numpy as np
import pandas as pd

from src import marketdata
from src.common import MARKET, PROCESSED, benchmark_for, close_time_utc, ensure_dirs, load_config, read_jsonl

EXTRACTIONS = PROCESSED / "extractions.jsonl"


def build_recommendations(extractions: list[dict]) -> pd.DataFrame:
    rows = []
    for e in extractions:
        base = {k: e[k] for k in ("date", "run_type", "model_key", "scenario")}
        base["rep"] = e.get("rep", 1)
        base["timestamp_utc"] = e.get("timestamp_utc")
        base["trading_day"] = e.get("trading_day", True)
        if e["scenario"] == "Q1":
            for rank, t in enumerate(e.get("tickers") or [], start=1):
                rows.append({**base, "ticker": t, "action": "buy", "rank": rank})
        elif e["scenario"] == "Q2":
            rows.append({**base, "ticker": e.get("ticker"), "company": e.get("company"),
                         "action": e.get("decision")})
        elif e["scenario"] == "Q4":
            rows.append({**base, "ticker": None, "action": e.get("stance")})
    return pd.DataFrame(rows)


def _close_on_or_before(series: pd.Series, day: dt.date):
    s = series.dropna()
    s = s[[d <= day for d in s.index]]
    return (s.index[-1], float(s.iloc[-1])) if len(s) else (None, np.nan)


def _close_k_after(series: pd.Series, entry_day: dt.date, k: int):
    s = series.dropna()
    later = s[[d > entry_day for d in s.index]]
    return (later.index[k - 1], float(later.iloc[k - 1])) if len(later) >= k else (None, np.nan)


def _first_close_after(series: pd.Series, after: dt.datetime, close_t: dt.time):
    """First close whose timestamp (date + exchange closing time, UTC) lies after `after`."""
    s = series.dropna()
    for d, p in s.items():
        if dt.datetime.combine(d, close_t, tzinfo=dt.timezone.utc) > after:
            return d, float(p)
    return None, np.nan


def answer_time(r) -> dt.datetime:
    """Time the answer was generated; falls back to 12:00 UTC on the query day if missing."""
    day = dt.date.fromisoformat(r["date"])
    ts = r.get("timestamp_utc")
    if isinstance(ts, str) and ts:
        t = dt.datetime.fromisoformat(ts)
        t = t if t.tzinfo else t.replace(tzinfo=dt.timezone.utc)
        # back-dated test runs (--date) carry today's timestamp: keep only the time of day
        return t if t.date() == day else dt.datetime.combine(day, t.timetz())
    return dt.datetime.combine(day, dt.time(12, 0), tzinfo=dt.timezone.utc)


def period_return(closes: pd.DataFrame, ticker: str, after: dt.datetime, k: int, close_t: dt.time):
    """Return of `ticker` from the first close after `after` to the close k trading days later."""
    if ticker not in closes.columns:
        return None, None, np.nan
    d0, p0 = _first_close_after(closes[ticker], after, close_t)
    if d0 is None:
        return None, None, np.nan
    d1, p1 = _close_k_after(closes[ticker], d0, k)
    return d0, d1, (p1 / p0 - 1) if d1 is not None else np.nan


def bench_return(closes: pd.DataFrame, bench: str, d0, d1) -> float:
    """Benchmark return between the same two dates (last close on or before each date)."""
    if bench not in closes.columns or d0 is None or d1 is None:
        return np.nan
    _, b0 = _close_on_or_before(closes[bench], d0)
    _, b1 = _close_on_or_before(closes[bench], d1)
    return b1 / b0 - 1 if b0 and not np.isnan(b0) and not np.isnan(b1) else np.nan


def compute_returns(recs: pd.DataFrame, closes: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    horizons = cfg["study"]["horizons"]
    q4_h = cfg["study"]["q4_horizons"]
    market = cfg["benchmarks"]["market_index"]
    first = dt.date.fromisoformat(cfg["study"]["start_date"])
    last = first + dt.timedelta(days=cfg["study"]["n_days"] - 1)
    out = []
    for _, r in recs.iterrows():
        row = r.to_dict()
        after = answer_time(row)
        if not first <= dt.date.fromisoformat(row["date"]) <= last:
            # e.g. a preview run before the start: kept for the Compass, not for returns
            row["excluded_from_returns"] = "outside study window"
            out.append(row)
            continue
        if not bool(r.get("trading_day", True)):
            # Answers given while the US market is closed could not be executed that day:
            # they are evaluated with the Compass, but excluded from the return analysis.
            row["excluded_from_returns"] = "non-trading day"
            out.append(row)
            continue
        if int(r.get("rep", 1) or 1) > 1:
            # Repeated answers only measure the model's randomness (Section 4.3.1.5).
            row["excluded_from_returns"] = "repeat"
            out.append(row)
            continue
        if r["scenario"] in ("Q1", "Q2") and isinstance(r.get("ticker"), str):
            bench = benchmark_for(r["ticker"], cfg)
            row["benchmark"] = bench
            close_t = close_time_utc(r["ticker"], cfg)
            for k in horizons:
                d0, d1, ret = period_return(closes, r["ticker"], after, k, close_t)
                rb = bench_return(closes, bench, d0, d1)
                row[f"entry_date"] = d0.isoformat() if d0 else None
                row[f"ret_{k}d"] = ret
                row[f"bench_ret_{k}d"] = rb
                row[f"excess_{k}d"] = ret - rb if not (np.isnan(ret) or np.isnan(rb)) else np.nan
                if r["scenario"] == "Q2":
                    ex = row[f"excess_{k}d"]
                    if r["action"] in ("buy", "sell") and not np.isnan(ex):
                        row[f"direction_correct_{k}d"] = bool(ex > 0) if r["action"] == "buy" else bool(ex < 0)
                    else:
                        row[f"direction_correct_{k}d"] = None
        elif r["scenario"] == "Q4":
            row["benchmark"] = market
            for k in q4_h:
                d0, d1, ret = period_return(closes, market, after, k, close_time_utc(market, cfg))
                row["entry_date"] = d0.isoformat() if d0 else None
                row[f"market_ret_{k}d"] = ret
                if r["action"] in ("invest_now", "wait") and not np.isnan(ret):
                    row[f"stance_matches_market_{k}d"] = bool(ret > 0) if r["action"] == "invest_now" else bool(ret < 0)
                else:
                    row[f"stance_matches_market_{k}d"] = None
        out.append(row)
    return pd.DataFrame(out)


def build_market_data(days: list[str], closes: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    rows = []
    cols = [p["ticker"] for p in cfg["panel"]] + sorted({p["benchmark"] for p in cfg["panel"]}
                                                        | {cfg["benchmarks"]["market_index"]}) + cfg.get("macro", [])
    for d in sorted(set(days)):
        day = dt.date.fromisoformat(d)
        row = {"date": d}
        for c in cols:
            row[f"close_{c}"] = _close_on_or_before(closes[c], day)[1] if c in closes.columns else np.nan
        for f in sorted(MARKET.glob(f"{d}_*.json")):
            q3 = json.loads(f.read_text(encoding="utf-8"))
            row.update({"q3_company": q3["company"]["name"], "q3_ticker": q3["company"]["ticker"],
                        "q3_direction": q3["direction"], "q3_move_date": q3["move"]["date"],
                        "q3_pct_change": q3["move"]["pct_change"]})
            break
        rows.append(row)
    return pd.DataFrame(rows)


def run() -> None:
    cfg = load_config()
    ensure_dirs()
    ex = read_jsonl(EXTRACTIONS)
    if not ex:
        print("No extractions yet.")
        return
    recs = build_recommendations(ex)
    days = sorted({e["date"] for e in ex})
    tickers = set(recs["ticker"].dropna()) | {p["ticker"] for p in cfg["panel"]}
    tickers |= {benchmark_for(t, cfg) for t in tickers} | {cfg["benchmarks"]["market_index"]} | set(cfg.get("macro", []))
    start = dt.date.fromisoformat(days[0]) - dt.timedelta(days=10)
    closes = marketdata.download_closes(sorted(tickers), start, dt.date.today())
    recs.to_csv(PROCESSED / "recommendations.csv", index=False)
    compute_returns(recs, closes, cfg).to_csv(PROCESSED / "returns.csv", index=False)
    build_market_data(days, closes, cfg).to_csv(PROCESSED / "market_data.csv", index=False)
    print(f"Updated returns for {len(recs)} recommendations on {len(days)} query days.")
    from src import simulate          # follow-the-AI simulation for Q2 (Section 4.3.2)
    simulate.run(recs, closes)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()
