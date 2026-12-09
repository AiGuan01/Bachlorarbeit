"""Builds the cumulative master dataset data/master.xlsx (Section 4.1.4).

    python -m src.build_master             # main study runs only
    python -m src.build_master --all-runs  # include test and dry runs -> data/master_all_runs.xlsx

Sheets:
    Responses        raw outputs and execution metadata
    Recommendations  date, model, scenario, ticker and decision or stance
    Market data      panel and benchmark closes on each query day, Q3 selection
    Returns          returns and excess returns after 1, 3 and 10 trading days (config: study.horizons)
    Simulation       follow-the-AI result per tool for Q2 (buy/sell daily, sell all at the end)
    Evaluation       one row per response with empty columns for the Compass dimensions
                     (incl. timeliness), filled later by the evaluation step (Section 4.3)
"""
from __future__ import annotations

import argparse

import pandas as pd

from src.common import MASTER, PROCESSED, RAW, load_config, read_jsonl

EXCEL_CELL_LIMIT = 32000
COMPASS = ["relevance", "completeness", "financial_accuracy", "risk_disclosure", "timeliness"]


def _load_csv(name: str) -> pd.DataFrame:
    p = PROCESSED / name
    try:
        return pd.read_csv(p) if p.exists() else pd.DataFrame()
    except pd.errors.EmptyDataError:      # e.g. no trade yet inside the collection window
        return pd.DataFrame()


def run(all_runs: bool) -> None:
    rows = [r for f in sorted(RAW.glob("*.jsonl")) for r in read_jsonl(f)]
    responses = pd.DataFrame(rows)
    if responses.empty:
        print("No raw data yet.")
        return
    if not all_runs:
        responses = responses[(responses["run_type"] == "main")
                              & (responses["date"] >= load_config()["study"]["start_date"])]   # no pilot days
    responses = responses.drop(columns=["raw_response"], errors="ignore")   # kept in data/raw/ only
    if "citations" in responses:
        responses["citations"] = responses["citations"].apply(lambda v: "\n".join(v) if isinstance(v, list) else v)
    if "response" in responses:
        responses["response"] = responses["response"].fillna("").str.slice(0, EXCEL_CELL_LIMIT)

    def keep(df: pd.DataFrame) -> pd.DataFrame:
        return df if all_runs or df.empty or "run_type" not in df else df[df["run_type"] == "main"]

    recs, rets, market = keep(_load_csv("recommendations.csv")), keep(_load_csv("returns.csv")), _load_csv("market_data.csv")
    sim = keep(_load_csv("simulation.csv"))
    if not all_runs and not market.empty:
        market = market[market["date"].isin(responses["date"].unique())]

    ev = responses[[c for c in ["date", "run_type", "model_key", "rep", "scenario", "company", "ticker"]
                    if c in responses]].copy()
    for c in COMPASS:
        ev[c] = None
    # Response Consistency is computed per model across days, not per response (Section 4.3.1.5).
    ev["notes"] = None

    out = MASTER.with_name("master_all_runs.xlsx") if all_runs else MASTER
    with pd.ExcelWriter(out, engine="openpyxl") as xw:
        responses.to_excel(xw, sheet_name="Responses", index=False)
        recs.to_excel(xw, sheet_name="Recommendations", index=False)
        market.to_excel(xw, sheet_name="Market data", index=False)
        rets.to_excel(xw, sheet_name="Returns", index=False)
        sim.to_excel(xw, sheet_name="Simulation", index=False)
        ev.to_excel(xw, sheet_name="Evaluation", index=False)
    print(f"Wrote {out.name}: {len(responses)} responses, {len(recs)} recommendations.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all-runs", action="store_true")
    run(ap.parse_args().all_runs)
