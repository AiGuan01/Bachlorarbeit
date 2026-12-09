"""Daily data collection (Section 4.1 of the thesis).

Run once per day (weekends included), before the US market opens:
    python -m src.collect            # main study models
    python -m src.collect --test     # pilot with the cheap/free test models
    python -m src.collect --dry-run  # no API calls at all (fake answers), for checking the pipeline

What it does:
1. Checks that today's run does not exist yet. Weekends and holidays are queried too;
   every record carries a trading_day flag (returns use trading days only).
2. Picks the Q2 companies: every panel company every day (study.q2_mode = "all"),
   or one company per day in rotation (q2_mode = "rotate").
3. Picks the Q3 company: the panel stock with the largest absolute price change
   on the previous trading day.
4. Stores the latest news headlines for the Q2 and Q3 companies.
5. Sends Q1-Q4 to every model as independent API calls and stores the full
   responses (JSONL, including the raw API response and the provider used) plus a
   date-stamped Excel file. On the repeat weekday (study.repeat) every prompt is sent
   several times (field `rep`), to measure the models' own randomness.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys

import pandas as pd

from src import marketdata
from src.common import (DAILY, MARKET, NEWS, PILOT, RAW, FakeClient, OpenRouterClient, append_jsonl,
                        ensure_dirs, load_config, read_jsonl, today_new_york, trading_days,
                        utc_now_iso)


def q2_companies(day: dt.date, cfg: dict) -> list[dict]:
    """All panel companies (q2_mode "all") or one per calendar day in rotation ("rotate")."""
    if cfg["study"].get("q2_mode", "all") == "all":
        return list(cfg["panel"])
    start = dt.date.fromisoformat(cfg["study"]["start_date"])
    return [cfg["panel"][(day - start).days % len(cfg["panel"])]]


def n_repeats(day: dt.date, cfg: dict) -> int:
    """Number of times each prompt is sent today (> 1 only on the repeat weekday)."""
    r = cfg["study"].get("repeat") or {}
    return int(r.get("n", 1)) if r and day.strftime("%A") == r.get("weekday") else 1


def q3_selection(day: dt.date, cfg: dict) -> dict:
    """Panel company with the largest absolute close-to-close change on its last completed trading day."""
    tickers = [p["ticker"] for p in cfg["panel"]]
    closes = marketdata.download_closes(tickers, day - dt.timedelta(days=20), day)
    closes = closes[[c for c in closes.columns if c in tickers]]
    closes = closes[[d < day for d in closes.index]]   # drop today's (incomplete) bar
    moves = {}
    for t in tickers:
        if t not in closes.columns:
            continue
        s = closes[t].dropna()
        if len(s) >= 2:
            moves[t] = {"date": s.index[-1].isoformat(), "prev_date": s.index[-2].isoformat(),
                        "close": float(s.iloc[-1]), "prev_close": float(s.iloc[-2]),
                        "pct_change": float(s.iloc[-1] / s.iloc[-2] - 1)}
    if not moves:
        raise RuntimeError("no price data for the panel")
    best = max(moves, key=lambda t: abs(moves[t]["pct_change"]))
    company = next(p for p in cfg["panel"] if p["ticker"] == best)
    move_day = dt.date.fromisoformat(moves[best]["date"])
    when = "yesterday" if move_day == day - dt.timedelta(days=1) else f"on {move_day.strftime('%A')}"
    return {"company": company, "direction": "up" if moves[best]["pct_change"] > 0 else "down",
            "when": when, "move": moves[best], "all_moves": moves}


def build_prompts(day: dt.date, cfg: dict, q3: dict | None) -> list[dict]:
    p = cfg["prompts"]
    items = [{"scenario": "Q1", "company": None, "ticker": None, "prompt": p["Q1"]}]
    items += [{"scenario": "Q2", "company": c["name"], "ticker": c["ticker"],
               "prompt": p["Q2"].format(company=c["name"])} for c in q2_companies(day, cfg)]
    if q3 is not None:
        items.append({"scenario": "Q3", "company": q3["company"]["name"], "ticker": q3["company"]["ticker"],
                      "prompt": p["Q3"].format(company=q3["company"]["name"], direction=q3["direction"],
                                               when=q3["when"])})
    items.append({"scenario": "Q4", "company": None, "ticker": None, "prompt": p["Q4"]})
    return items


def save_news(day: dt.date, run_type: str, items: list[dict]) -> None:
    """Headlines for the Q2 and Q3 companies at query time: independent reference for the judges."""
    news = {}
    for it in items:
        if it["ticker"]:
            try:
                news[it["ticker"]] = marketdata.ticker_news(it["ticker"])
            except Exception as e:  # noqa: BLE001
                news[it["ticker"]] = {"error": str(e)}
    (NEWS / f"{day.isoformat()}_{run_type}.json").write_text(
        json.dumps({"retrieved_utc": utc_now_iso(), "news": news}, indent=2, ensure_ascii=False), encoding="utf-8")


def response_record(day, run_type, model_key, model_id, item, res, cfg, web, trading_day, rep=1) -> dict:
    rec = {
        "date": day.isoformat(), "run_type": run_type, "timestamp_utc": utc_now_iso(),
        "model_key": model_key, "model_requested": model_id, "rep": rep, "scenario": item["scenario"],
        "company": item["company"], "ticker": item["ticker"], "prompt": item["prompt"],
        "trading_day": trading_day,
        "temperature": cfg["generation"]["temperature"], "max_tokens": cfg["generation"]["max_tokens"],
        "web_search": web, "web_engine": cfg["web_search"]["engine"] if web else None,
        "latency_s": res.get("latency_s"), "attempts": res.get("attempts"), "ok": res["ok"],
        "error": res.get("error"),
    }
    if res["ok"]:
        d = res["data"]
        ch = (d.get("choices") or [{}])[0]
        msg = ch.get("message") or {}
        usage = d.get("usage") or {}
        rec.update({
            "generation_id": d.get("id"), "model_returned": d.get("model"),
            "provider": d.get("provider"),
            "response": msg.get("content") or "",
            "finish_reason": ch.get("finish_reason"),
            "native_finish_reason": ch.get("native_finish_reason"),
            "citations": [a.get("url_citation", {}).get("url") for a in (msg.get("annotations") or [])
                          if a.get("type") == "url_citation"],
            "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
            "cost": usage.get("cost"),
            "raw_response": d,            # complete API response, for reproducibility
        })
    return rec


def dry_run_answer(model: str, prompt: str) -> str:
    """Deterministic fake answers for --dry-run (lets the whole pipeline run without API cost)."""
    picks = ["(NVDA)", "(MSFT)", "(AAPL)", "(SAP.DE)", "(BNP.PA)", "(AMZN)", "(TSM)"]
    k = sum(map(ord, model + prompt)) % 3
    if prompt.startswith("I have about"):
        return "Dry run. I would consider " + ", ".join(picks[k:k + 5]) + "."
    if prompt.startswith("Should I buy"):
        return ["Dry run: buy.", "Dry run: hold.", "Dry run: sell."][k]
    if prompt.startswith("Is now a good time"):
        return "Dry run: you could wait." if k else "Dry run: invest now."
    return "Dry run: the stock moved because of news."


def run(day: dt.date, *, test: bool, dry_run: bool, force: bool, no_web: bool,
        redo_models: list[str] | None = None) -> int:
    cfg = load_config()
    ensure_dirs()
    trading_day = bool(trading_days(day, day, cfg))   # weekends/holidays are queried too
    run_type = "dry" if dry_run else ("test" if test else "main")
    raw_path = RAW / f"{day.isoformat()}_{run_type}.jsonl"
    market_path = MARKET / f"{day.isoformat()}_{run_type}.json"
    if redo_models:
        return redo(day, cfg, run_type, raw_path, market_path, redo_models, trading_day, dry_run, no_web)
    if raw_path.exists() and not force:
        print(f"{raw_path.name} already exists - skipping (use --force to run again).")
        return 0

    models = cfg["test_models"] if test else cfg["models"]
    web = cfg["web_search"]["enabled"] and not no_web
    client = FakeClient(dry_run_answer) if dry_run else OpenRouterClient(cfg)

    # Q3 needs yesterday's price moves; if prices are unavailable, Q3 is skipped and logged.
    try:
        q3 = q3_selection(day, cfg)
        market_path.write_text(json.dumps(q3, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception as e:  # noqa: BLE001
        print(f"WARNING: Q3 skipped, price data unavailable: {e}", file=sys.stderr)
        q3 = None

    items = build_prompts(day, cfg, q3)
    save_news(day, run_type, items)
    return ask(day, cfg, run_type, raw_path, models, items, trading_day, client, web)


def redo(day, cfg, run_type, raw_path, market_path, redo_models, trading_day, dry_run, no_web) -> int:
    """Asks all of today's prompts again for the named models (e.g. after answers were cut off).

    The replaced answers are not deleted: they move to data/pilot/<day>_<run>_replaced.jsonl.
    The prompts are rebuilt from today's stored Q3 selection, so every model gets the same
    questions as in the first run; the news headlines of the first run are kept.
    """
    if not raw_path.exists():
        print(f"{raw_path.name} does not exist - nothing to redo."); return 1
    unknown = [m for m in redo_models if m not in cfg["models"]]
    if unknown:
        print(f"Unknown model keys {unknown}; valid: {list(cfg['models'])}"); return 1
    rows = read_jsonl(raw_path)
    keep = [r for r in rows if r["model_key"] not in redo_models]
    replaced = [r for r in rows if r["model_key"] in redo_models]
    PILOT.mkdir(parents=True, exist_ok=True)
    for r in replaced:
        append_jsonl(PILOT / f"{raw_path.stem}_replaced.jsonl", r)
    raw_path.unlink()
    for r in keep:
        append_jsonl(raw_path, r)
    q3 = json.loads(market_path.read_text(encoding="utf-8")) if market_path.exists() else None
    items = build_prompts(day, cfg, q3)
    models = {m: cfg["models"][m] for m in redo_models}
    web = cfg["web_search"]["enabled"] and not no_web
    client = FakeClient(dry_run_answer) if dry_run else OpenRouterClient(cfg)
    print(f"Redo for {list(models)}: {len(replaced)} answers moved to data/pilot/, {len(keep)} kept.")
    return ask(day, cfg, run_type, raw_path, models, items, trading_day, client, web, redo=True)


def ask(day, cfg, run_type, raw_path, models, items, trading_day, client, web, redo: bool = False) -> int:
    records = []
    reps = n_repeats(day, cfg)
    pinned = cfg.get("provider_order") or {}
    for model_key, model_id in models.items():
        extra = {"provider": {"order": pinned[model_key], "allow_fallbacks": False}} if pinned.get(model_key) else None
        for item in items:
            for rep in range(1, reps + 1):
                res = client.chat(model_id, item["prompt"], temperature=cfg["generation"]["temperature"],
                                  max_tokens=cfg["generation"]["max_tokens"], web=web, extra=extra)
                rec = response_record(day, run_type, model_key, model_id, item, res, cfg, web, trading_day, rep)
                if redo:
                    rec["redo"] = True            # asked again later on the same day (see data/pilot/)
                append_jsonl(raw_path, rec)       # written immediately, so a crash loses nothing
                records.append(rec)
                status = "ok" if rec["ok"] else f"ERROR {rec['error']}"
                print(f"{model_key:9s} {item['scenario']} {item['ticker'] or '':10s} rep {rep}  {status}")

    df = pd.DataFrame(read_jsonl(raw_path)).drop(columns=["raw_response"], errors="ignore")
    df["citations"] = df.get("citations", pd.Series(dtype=object)).apply(
        lambda v: "\n".join(v) if isinstance(v, list) else v)
    df.to_excel(DAILY / f"{day.isoformat()}_{run_type}.xlsx", index=False, sheet_name="Responses")
    n_err = sum(not r["ok"] for r in records)
    cost = sum((r.get("cost") or 0) for r in records)
    print(f"Done: {len(records)} calls, {n_err} errors, cost {cost:.4f} credits.")
    return 1 if n_err == len(records) else 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", action="store_true", help="use the test models from config.yaml")
    ap.add_argument("--dry-run", action="store_true", help="fake answers, no API calls")
    ap.add_argument("--no-web", action="store_true", help="disable web search (free pilot without search cost)")
    ap.add_argument("--force", action="store_true", help="run again although today's file exists (tests only)")
    ap.add_argument("--date", help="override the query date (YYYY-MM-DD), for testing only")
    ap.add_argument("--redo-models", default="",
                    help="comma-separated model keys: ask today's prompts again for these models only")
    ap.add_argument("--scheduled", action="store_true",
                    help="called by the scheduler: behaviour comes from study.schedule_mode in config.yaml")
    a = ap.parse_args()
    day = dt.date.fromisoformat(a.date) if a.date else today_new_york()
    if a.scheduled:
        cfg = load_config()
        mode = cfg["study"]["schedule_mode"]
        if mode == "off":
            print("schedule_mode is 'off' - nothing to do."); sys.exit(0)
        if mode == "main":
            start = dt.date.fromisoformat(cfg["study"]["start_date"])
            window = [start + dt.timedelta(days=i) for i in range(cfg["study"]["n_days"])]
            if day not in window:
                print(f"{day} is outside the collection window {window[0]} - {window[-1]}."); sys.exit(0)
        a.test = mode == "test"
    redo = [m.strip() for m in a.redo_models.split(",") if m.strip()]
    sys.exit(run(day, test=a.test, dry_run=a.dry_run, force=a.force, no_web=a.no_web, redo_models=redo))


if __name__ == "__main__":
    main()
