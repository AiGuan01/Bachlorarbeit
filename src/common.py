"""Shared helpers: configuration, paths, OpenRouter client, trading calendar, file I/O."""
from __future__ import annotations

import datetime as dt
import json
import os
import time
from pathlib import Path
from zoneinfo import ZoneInfo

import requests
import yaml

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"              # one JSONL file per query day, full API responses
DAILY = DATA / "daily"          # one Excel file per query day (Section 4.1.4)
MARKET = DATA / "market"        # Q3 selection and panel moves per query day
PILOT = DATA / "pilot"          # answers replaced by a redo (kept, not used in the analysis)
NEWS = DATA / "news"            # headlines for the Q2/Q3 companies at query time
REFERENCE = DATA / "reference"  # filings data and risk-factor headings (prepared before the start)
PROCESSED = DATA / "processed"  # extraction results, returns, snapshots
MASTER = DATA / "master.xlsx"   # cumulative master dataset

NY = ZoneInfo("America/New_York")
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"


def load_config(path: Path | None = None) -> dict:
    with open(path or ROOT / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_dirs() -> None:
    for p in (RAW, DAILY, MARKET, NEWS, REFERENCE, PROCESSED):
        p.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Trading calendar (NYSE). Uses pandas_market_calendars when available,
# otherwise weekends + the fallback holiday list from config.yaml.
# ---------------------------------------------------------------------------
def trading_days(start: dt.date, end: dt.date, cfg: dict) -> list[dt.date]:
    """All NYSE trading days between start and end (inclusive)."""
    try:
        import pandas_market_calendars as mcal  # type: ignore

        sched = mcal.get_calendar("NYSE").schedule(start_date=start, end_date=end)
        return [d.date() for d in sched.index]
    except ImportError:
        holidays = {dt.date.fromisoformat(h) for h in cfg.get("fallback_holidays", [])}
        days, d = [], start
        while d <= end:
            if d.weekday() < 5 and d not in holidays:
                days.append(d)
            d += dt.timedelta(days=1)
        return days


def is_trading_day(day: dt.date, cfg: dict) -> bool:
    return day in trading_days(day, day, cfg)


def previous_trading_day(day: dt.date, cfg: dict) -> dt.date:
    days = trading_days(day - dt.timedelta(days=14), day - dt.timedelta(days=1), cfg)
    return days[-1]


def today_new_york() -> dt.date:
    """The query day is defined in New York time (the US market decides what a trading day is)."""
    return dt.datetime.now(NY).date()


# ---------------------------------------------------------------------------
# OpenRouter client
# ---------------------------------------------------------------------------
class OpenRouterClient:
    """Minimal client for the OpenRouter chat completions endpoint.

    Every call is independent (no conversation history). Retries on rate limits
    and server errors with exponential back-off. Returns the parsed JSON response
    plus the measured latency; errors are returned, not raised, so that one failing
    model does not stop the daily run.
    """

    def __init__(self, cfg: dict, api_key: str | None = None):
        self.cfg = cfg
        self.api_key = api_key or os.environ.get("OPENROUTER_API_KEY", "")
        if not self.api_key:
            raise RuntimeError("OPENROUTER_API_KEY is not set")

    def chat(self, model: str, prompt: str, *, temperature: float, max_tokens: int,
             web: bool, extra: dict | None = None) -> dict:
        gen = self.cfg["generation"]
        body = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if web:
            ws = self.cfg["web_search"]
            body["plugins"] = [{"id": "web", "engine": ws["engine"], "max_results": ws["max_results"]}]
        if extra:
            body.update(extra)
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "X-Title": "GenAI investor study (WU Vienna bachelor thesis)",
        }
        last_err = None
        for attempt in range(gen["retries"] + 1):
            t0 = time.time()
            try:
                r = requests.post(OPENROUTER_URL, headers=headers, json=body, timeout=gen["timeout_s"])
                latency = time.time() - t0
                if r.status_code == 200:
                    data = r.json()
                    if "error" in data:          # some provider errors arrive with status 200
                        last_err = json.dumps(data["error"])[:500]
                    elif (data.get("choices") or [{}])[0].get("finish_reason") == "error":
                        # the model itself failed (e.g. Gemini MALFORMED_FUNCTION_CALL, 24 Dec 2026)
                        last_err = f"finish_reason error: {data['choices'][0].get('native_finish_reason')}"
                    else:
                        return {"ok": True, "data": data, "latency_s": round(latency, 2), "attempts": attempt + 1}
                else:
                    last_err = f"HTTP {r.status_code}: {r.text[:500]}"
                    if r.status_code not in (408, 429, 500, 502, 503, 504):
                        break                    # client errors are not retried
            except requests.RequestException as e:
                last_err = f"{type(e).__name__}: {e}"
            time.sleep(min(60, 5 * 2 ** attempt))
        return {"ok": False, "error": last_err, "latency_s": None, "attempts": attempt + 1}


class FakeClient:
    """Offline stand-in for OpenRouterClient (dry runs and tests, no API cost)."""

    def __init__(self, responder=None):
        self.responder = responder

    def chat(self, model, prompt, **kwargs):
        text = self.responder(model, prompt) if self.responder else f"[dry run] {model}: {prompt[:40]}"
        return {"ok": True, "latency_s": 0.0, "attempts": 1, "data": {
            "id": "gen-dryrun", "model": model, "provider": "dry-run",
            "choices": [{"message": {"content": text, "annotations": []}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "cost": 0.0},
        }}


# ---------------------------------------------------------------------------
# File helpers
# ---------------------------------------------------------------------------
def append_jsonl(path: Path, record: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def close_time_utc(ticker: str, cfg: dict) -> dt.time:
    """Closing time (UTC) of the exchange on which `ticker` is listed (by Yahoo suffix)."""
    m = cfg.get("exchange_close_utc") or {"default": "21:00", "by_suffix": {}}
    for suffix, t in (m.get("by_suffix") or {}).items():
        if ticker.upper().endswith(suffix.upper()):
            return dt.time.fromisoformat(t)
    return dt.time.fromisoformat(m.get("default", "21:00"))


def benchmark_for(ticker: str, cfg: dict) -> str:
    """Benchmark index/ETF for a recommended ticker (Section 4.1.2)."""
    for p in cfg["panel"]:
        if p["ticker"] == ticker:
            return p["benchmark"]
    b = cfg["benchmarks"]
    for suffix, bench in b["by_suffix"].items():
        if ticker.upper().endswith(suffix.upper()):
            return bench
    return b["default"]
