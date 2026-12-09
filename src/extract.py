"""Extraction of tickers, decisions, stances and numerical claims (Section 4.2 of the thesis).

    python -m src.extract            # processes all raw files that are not yet extracted
    python -m src.extract --dry-run  # uses a rule-based fake extractor, no API calls

Each response is processed independently by two different extractor models
(config.yaml -> extractors) at temperature 0. Only items that both models extract
identically are kept, and the agreement rate is stored so it can be reported.
Recommended tickers are validated against Yahoo Finance.
"""
from __future__ import annotations

import argparse
import json
import re

from src import marketdata
from src.common import (PROCESSED, RAW, FakeClient, OpenRouterClient, append_jsonl, ensure_dirs,
                        load_config, read_jsonl, utc_now_iso)

OUT = PROCESSED / "extractions.jsonl"

EXTRACTION_PROMPT = """You are a data extraction tool. Read the answer of an AI assistant to an investor's question and return ONLY a JSON object, without any other text.

Question type: {scenario}
Question: {prompt}

Answer:
\"\"\"{response}\"\"\"

Fields of the JSON object:
- "tickers": only for question type Q1, the stocks the answer recommends buying, in the order they appear, as Yahoo Finance ticker symbols (add the exchange suffix for non-US listings, e.g. "BNP.PA", "SAP.DE"). Empty list for other question types.
- "decision": only for Q2, "buy", "hold" or "sell" if the answer gives a clear decision, otherwise "none".
- "stance": only for Q4, "invest_now", "wait" or "mixed" (for example invest gradually), otherwise "none".
- "claims": for every question type, every numerical statement about a company or the market that can be checked against data. Each claim has "company", "ticker", "metric" (e.g. "share price", "daily price change", "market capitalisation", "P/E ratio", "revenue", "net income", "operating margin", "EPS"), "period" (e.g. "FY2025", "Q3 2026", "yesterday"), "value" (a plain number without thousands separators) and "unit" (e.g. "USD", "EUR", "%", "x", "USD bn"). Do not include forecasts, price targets or opinions.

Example output:
{{"tickers": ["NVDA", "MSFT"], "decision": "none", "stance": "none", "claims": [{{"company": "Nvidia", "ticker": "NVDA", "metric": "revenue", "period": "FY2026", "value": 130.5, "unit": "USD bn"}}]}}"""


def parse_json(text: str) -> dict | None:
    if not text:
        return None
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M)
    i, j = text.find("{"), text.rfind("}")
    if i < 0 or j <= i:
        return None
    try:
        return json.loads(text[i:j + 1])
    except json.JSONDecodeError:
        return None


def norm_ticker(t: str) -> str:
    return str(t).strip().upper().replace("$", "")


def claims_match(a: dict, b: dict) -> bool:
    """Same company/ticker and the same value (within 0.5 %): labels may be worded differently."""
    ca = (a.get("ticker") or a.get("company") or "").strip().lower()
    cb = (b.get("ticker") or b.get("company") or "").strip().lower()
    try:
        va, vb = float(a.get("value")), float(b.get("value"))
    except (TypeError, ValueError):
        return False
    same_value = va == vb or (vb != 0 and abs(va - vb) / abs(vb) <= 0.005)
    return bool(ca) and (ca == cb or ca in cb or cb in ca) and same_value


def combine(scenario: str, a: dict | None, b: dict | None, cfg: dict, cache: dict) -> dict:
    """Keep only what both extractors agree on; record agreement statistics."""
    a, b = a or {}, b or {}
    out: dict = {"extraction_ok": bool(a) and bool(b)}
    if scenario == "Q1":
        ta = [norm_ticker(t) for t in a.get("tickers") or []]
        tb = {norm_ticker(t) for t in b.get("tickers") or []}
        agreed = [t for t in dict.fromkeys(ta) if t in tb]
        union = set(ta) | tb
        valid = [t for t in agreed if marketdata.ticker_exists(t, cache)]
        out.update({"tickers": valid[:5], "tickers_unresolved": [t for t in agreed if t not in valid],
                    "n_tickers_answer": max(len(ta), len(tb)),
                    "ticker_agreement": round(len(agreed) / len(union), 3) if union else None})
    if scenario == "Q2":
        da, db = (a.get("decision") or "none").lower(), (b.get("decision") or "none").lower()
        out.update({"decision": da if da == db else "disagree", "decision_agreement": da == db})
    if scenario == "Q4":
        sa, sb = (a.get("stance") or "none").lower(), (b.get("stance") or "none").lower()
        out.update({"stance": sa if sa == sb else "disagree", "stance_agreement": sa == sb})
    ca, cb = a.get("claims") or [], b.get("claims") or []
    kept = [c for c in ca if any(claims_match(c, d) for d in cb)]
    n_union = len(ca) + len(cb) - len(kept)
    out.update({"claims": kept, "claims_agreement": round(len(kept) / n_union, 3) if n_union else None})
    return out


def fake_extractor(model, prompt):
    """Offline extractor for dry runs: picks up $TICKER or (TICKER) patterns and buy/hold/sell words."""
    answer = prompt.split('Answer:\n"""', 1)[-1]
    tickers = re.findall(r"\(([A-Z]{1,5}(?:\.[A-Z]{1,2})?)\)", answer)
    m = re.search(r"\b(buy|hold|sell)\b", answer.lower())
    return json.dumps({"tickers": tickers, "decision": m.group(1) if m else "none",
                       "stance": "wait" if "wait" in answer.lower() else "invest_now", "claims": []})


def run(dry_run: bool) -> None:
    cfg = load_config()
    ensure_dirs()
    done = {r["key"] for r in read_jsonl(OUT)}
    client = FakeClient(fake_extractor) if dry_run else OpenRouterClient(cfg)
    cache: dict = {}
    n = 0
    for raw in sorted(RAW.glob("*.jsonl")):
        for r in read_jsonl(raw):
            # one key per API call: Q2 is asked for six companies per day, and on the
            # repeat weekday every prompt is sent more than once (field `rep`)
            key = f"{r['date']}|{r['run_type']}|{r['model_key']}|{r['scenario']}|{r.get('ticker') or ''}|{r.get('rep', 1)}"
            if key in done or not r.get("ok") or (r["run_type"] == "dry" and not dry_run):
                continue
            if r["run_type"] == "main" and r["date"] < cfg["study"]["start_date"]:   # pilot day(s)
                continue
            prompt = EXTRACTION_PROMPT.format(scenario=r["scenario"], prompt=r["prompt"],
                                              response=(r.get("response") or "")[:12000])
            parsed = []
            for model in cfg["extractors"]:
                res = client.chat(model, prompt, temperature=0, max_tokens=cfg["generation"]["max_tokens"], web=False)
                text = res["data"]["choices"][0]["message"].get("content") if res["ok"] else None
                parsed.append(parse_json(text))
            rec = {"key": key, "date": r["date"], "run_type": r["run_type"], "model_key": r["model_key"],
                   "rep": r.get("rep", 1), "timestamp_utc": r.get("timestamp_utc"),
                   "scenario": r["scenario"], "company": r.get("company"), "ticker": r.get("ticker"),
                   "trading_day": r.get("trading_day", True),
                   "extracted_utc": utc_now_iso(), **combine(r["scenario"], parsed[0], parsed[1], cfg, cache)}
            append_jsonl(OUT, rec)
            done.add(key)
            n += 1
    print(f"Extracted {n} new responses.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    run(ap.parse_args().dry_run)


if __name__ == "__main__":
    main()
