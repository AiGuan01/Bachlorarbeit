"""Follow-the-AI simulation for Q2 (Section 4.3.2): what would an investor have earned
who followed each tool's daily buy/hold/sell answers for the whole collection window?

    python -m src.simulate          # also called automatically at the end of src.prices

Rules (fixed before the start of the collection):
    BUY   invest a fixed amount (100) in the stock at the entry price
    HOLD  do nothing
    SELL  sell the whole position in the stock at the entry price (no short selling)
    END   all remaining positions are sold at the last close on or before the last day
          of the collection window (study.start_date + n_days - 1)
Entry price: the first close of the stock's own exchange after the answer was generated
(same rule as src.prices). Only trading days within the study window and the first answer
of a day (rep = 1) are used.
Returns are computed in the stock's local currency (exchange-rate effects are excluded):
    return = (sale proceeds + value of the positions sold at the end) / amount invested - 1
A tool that never says BUY keeps the money in cash (return 0 %, flagged in `note`).
The five tools are compared with each other. One reference row, "all_buy", buys every panel
stock every trading day; a tool above it selected stocks better than buying everything.
Output: data/processed/simulation.csv
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from src import marketdata
from src.common import PROCESSED, close_time_utc, load_config
from src.prices import _close_on_or_before, _first_close_after, answer_time

AMOUNT = 100.0
OUT = PROCESSED / "simulation.csv"


def end_of_window(cfg: dict) -> dt.date:
    start = dt.date.fromisoformat(cfg["study"]["start_date"])
    return start + dt.timedelta(days=cfg["study"]["n_days"] - 1)


def _trades(rows: pd.DataFrame, closes: pd.DataFrame, cfg: dict, end: dt.date) -> list[dict]:
    """Executable trades (entry date and price) in chronological order of execution."""
    trades = []
    for _, r in rows.iterrows():
        t = r["ticker"]
        if r["action"] not in ("buy", "sell") or t not in closes.columns:
            continue
        d0, p0 = _first_close_after(closes[t], answer_time(r.to_dict()), close_time_utc(t, cfg))
        if d0 is None or d0 > end or np.isnan(p0):
            continue
        trades.append({"date": d0, "ts": str(r.get("timestamp_utc")), "ticker": t,
                       "action": r["action"], "price": p0})
    return sorted(trades, key=lambda x: (x["date"], x["ts"]))


def run_portfolio(trades: list[dict], closes: pd.DataFrame, end: dt.date) -> dict:
    shares: dict[str, float] = {}
    invested = proceeds = 0.0
    n_buy = n_sell = 0
    for tr in trades:
        if tr["action"] == "buy":
            shares[tr["ticker"]] = shares.get(tr["ticker"], 0.0) + AMOUNT / tr["price"]
            invested += AMOUNT
            n_buy += 1
        elif shares.get(tr["ticker"], 0.0) > 0:          # sell only what is held
            proceeds += shares.pop(tr["ticker"]) * tr["price"]
            n_sell += 1
    final_value = proceeds
    for t, q in shares.items():                            # liquidate at the end of the window
        _, p_end = _close_on_or_before(closes[t], end)
        final_value += q * p_end
    # A tool that never recommends buying leaves the investor in cash: return 0 %.
    # It is flagged, because its rank then reflects the market direction, not stock selection.
    return {"n_buy": n_buy, "n_sell_executed": n_sell, "invested": invested,
            "final_value": round(final_value, 2),
            "return": final_value / invested - 1 if invested else 0.0,
            "note": None if invested else "never bought: stayed in cash"}


def simulate(recs: pd.DataFrame, closes: pd.DataFrame, cfg: dict, run_type: str = "main") -> pd.DataFrame:
    q2 = recs[(recs["scenario"] == "Q2") & (recs["run_type"] == run_type)].copy()
    if q2.empty:
        return pd.DataFrame()
    q2 = q2[q2["trading_day"].astype(bool) & (q2["rep"].fillna(1).astype(int) == 1)]
    end = end_of_window(cfg)
    start = cfg["study"]["start_date"]
    q2 = q2[(q2["date"].astype(str) >= start) & (q2["date"].astype(str) <= end.isoformat())]
    if q2.empty:
        return pd.DataFrame()
    out = []
    for m in sorted(q2["model_key"].unique()):
        res = run_portfolio(_trades(q2[q2["model_key"] == m], closes, cfg, end), closes, end)
        out.append({"model_key": m, **res})
    # reference: buy every panel stock on every query day (timestamps taken from the first tool)
    ref = q2[q2["model_key"] == sorted(q2["model_key"].unique())[0]].copy()
    ref["action"] = "buy"
    out.append({"model_key": "all_buy (reference)",
                **run_portfolio(_trades(ref, closes, cfg, end), closes, end)})
    df = pd.DataFrame(out)
    tools = ~df["model_key"].str.startswith("all_buy")
    df.loc[tools, "rank"] = df.loc[tools, "return"].rank(ascending=False, method="min")
    df["window_end"] = end.isoformat()
    df["run_type"] = run_type
    return df


def run(recs: pd.DataFrame | None = None, closes: pd.DataFrame | None = None) -> None:
    cfg = load_config()
    if recs is None:
        p = PROCESSED / "recommendations.csv"
        if not p.exists():
            print("No recommendations yet.")
            return
        recs = pd.read_csv(p)
    if closes is None:
        tickers = sorted(set(recs.loc[recs["scenario"] == "Q2", "ticker"].dropna()))
        start = dt.date.fromisoformat(cfg["study"]["start_date"]) - dt.timedelta(days=10)
        closes = marketdata.download_closes(tickers, start, dt.date.today())
    frames = [simulate(recs, closes, cfg, rt) for rt in sorted(recs["run_type"].dropna().unique())]
    df = pd.concat([f for f in frames if not f.empty], ignore_index=True) if any(
        not f.empty for f in frames) else pd.DataFrame()
    df.to_csv(OUT, index=False)
    print(f"Simulation: {len(df)} rows written to {OUT.name}.")


if __name__ == "__main__":
    run()
