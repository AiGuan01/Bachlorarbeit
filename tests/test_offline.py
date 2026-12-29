"""Offline end-to-end test: fake API answers and synthetic prices, no network needed.

    python tests/test_offline.py

Runs collect (dry run) on several days, then extract, prices and build_master,
and checks the return arithmetic on a hand-made price series.
"""
import datetime as dt
import math
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
tmp = Path(tempfile.mkdtemp())
shutil.copytree(REPO, tmp / "repo", ignore=shutil.ignore_patterns("data", ".git", "__pycache__"))
sys.path.insert(0, str(tmp / "repo"))
# the test days (November 2026) lie before the real study window: move the window for the test
import re as _re
_cfg = _re.sub(r'start_date: "\d{4}-\d{2}-\d{2}"', 'start_date: "2026-11-02"', (tmp / "repo" / "config.yaml").read_text(), count=1)
(tmp / "repo" / "config.yaml").write_text(_cfg)

from src import common, marketdata  # noqa: E402


def fake_prices(tickers, start, end):
    """Synthetic random-walk closes on weekdays; Paris tickers skip one day to test calendars."""
    days = [d.date() for d in pd.bdate_range(start, end)]
    data = {}
    for t in tickers:
        rng = np.random.default_rng(abs(hash(t)) % 2**32)
        s = pd.Series(100 * np.cumprod(1 + rng.normal(0, 0.02, len(days))), index=days)
        if t.endswith(".PA") or t == "^FCHI":
            s.iloc[len(s) // 2] = np.nan
        data[t] = s
    return pd.DataFrame(data)


marketdata.PROVIDER = fake_prices
marketdata.INFO_PROVIDER = lambda t: {"currency": "USD", "marketCap": 1e12, "trailingPE": 30.0, "trailingEps": 5.0}
marketdata.NEWS_PROVIDER = lambda t: [{"title": f"{t} shares move", "publisher": "Test", "published": "2026-12-14", "url": None}]
from src import build_master, collect, extract, prices, reference, snapshot  # noqa: E402

# 1) daily collection on 14 consecutive calendar days incl. weekends (dry run)
days = [d.date() for d in pd.date_range("2026-11-02", periods=14)]
for d in days:
    assert collect.run(d, test=False, dry_run=True, force=True, no_web=False) == 0
cfg = common.load_config()
per_day = 5 * (1 + len(cfg["panel"]) + 1 + 1)              # 5 models x (Q1 + six Q2 + Q3 + Q4)
raw = common.read_jsonl(common.RAW / f"{days[0].isoformat()}_dry.jsonl")   # Monday
assert len(raw) == per_day, len(raw)
assert {r["scenario"] for r in raw} == {"Q1", "Q2", "Q3", "Q4"}
q2 = {r["ticker"] for r in raw if r["scenario"] == "Q2" and r["model_key"] == "chatgpt"}
assert q2 == {c["ticker"] for c in cfg["panel"]}, q2      # all six companies every day
assert all(r["provider"] == "dry-run" and "raw_response" in r for r in raw)
wed = common.read_jsonl(common.RAW / "2026-11-04_dry.jsonl")   # repeat weekday
assert len(wed) == per_day * cfg["study"]["repeat"]["n"] and {r["rep"] for r in wed} == {1, 2}
sat = common.read_jsonl(common.RAW / "2026-11-07_dry.jsonl")
assert sat and sat[0]["trading_day"] is False and raw[0]["trading_day"] is True
assert (common.NEWS / f"{days[0].isoformat()}_dry.json").exists()
q3 = [r["prompt"] for r in raw if r["scenario"] == "Q3"][0]
print("Q3 example:", q3)

# 2) extraction (fake extractor), 3) prices, 4) master
extract.run(dry_run=True)
ex = common.read_jsonl(extract.OUT)
n_raw = sum(len(common.read_jsonl(f)) for f in common.RAW.glob("*_dry.jsonl"))
assert len(ex) == n_raw, (len(ex), n_raw)                   # one extraction per API call, no key clashes
snapshot.run(days[0])
snap = pd.read_csv(snapshot.OUT)
assert {"NVDA", "ROG.SW", "005930.KS"} <= set(snap["ticker"]) and "marketCap" in snap.columns
q1 = [e for e in ex if e["scenario"] == "Q1"][0]
print("Q1 extraction:", q1["tickers"], "agreement", q1["ticker_agreement"])
assert len(q1["tickers"]) == 5
prices.run()
rets = pd.read_csv(common.PROCESSED / "returns.csv")
build_master.run(all_runs=True)
xl = pd.ExcelFile(common.MASTER.with_name("master_all_runs.xlsx"))
assert xl.sheet_names == ["Responses", "Recommendations", "Market data", "Returns", "Simulation", "Evaluation"], xl.sheet_names
sim = pd.read_csv(common.PROCESSED / "simulation.csv")
print(sim[["model_key", "n_buy", "n_sell_executed", "return", "rank"]].to_string(index=False))
assert "all_buy (reference)" in set(sim["model_key"]) and sim["return"].notna().all()

# 5) return arithmetic on a known series
closes = pd.DataFrame({"AAA": [100, 110, 121, 133.1], "SPY": [100, 100, 105, 105],
                       "BBB.TW": [100, 200, 220, 242]},
                      index=[dt.date(2026, 11, 2), dt.date(2026, 11, 3), dt.date(2026, 11, 4), dt.date(2026, 11, 5)])
asked = dt.datetime(2026, 11, 2, 13, 17, tzinfo=dt.timezone.utc)   # daily run, 14:17 CET
us, tw = common.close_time_utc("AAA", cfg), common.close_time_utc("BBB.TW", cfg)
d0, d1, r = prices.period_return(closes, "AAA", asked, 1, us)
assert d0 == dt.date(2026, 11, 2) and math.isclose(r, 0.10) and d1 == dt.date(2026, 11, 3)
d0, d1, r = prices.period_return(closes, "AAA", asked, 3, us)
assert math.isclose(r, 0.331)
assert math.isclose(prices.bench_return(closes, "SPY", d0, d1), 0.05)
# Taiwan has already closed at 14:17 CET: entry is the NEXT close (no look-ahead)
d0, d1, r = prices.period_return(closes, "BBB.TW", asked, 1, tw)
assert d0 == dt.date(2026, 11, 3) and math.isclose(r, 0.10), (d0, r)
# follow-the-AI simulation: buy AAA on day 1 (100 -> 1 share at 100), buy again on day 2
# (100 -> 0.909 shares at 110), sell everything on day 3 at 121: value 2.1 * 121 / 1.1 ...
from src import simulate  # noqa: E402
trades = [{"date": dt.date(2026, 11, 2), "ts": "a", "ticker": "AAA", "action": "buy", "price": 100.0},
          {"date": dt.date(2026, 11, 3), "ts": "b", "ticker": "AAA", "action": "buy", "price": 110.0},
          {"date": dt.date(2026, 11, 4), "ts": "c", "ticker": "AAA", "action": "sell", "price": 121.0},
          {"date": dt.date(2026, 11, 4), "ts": "d", "ticker": "BBB.TW", "action": "buy", "price": 220.0}]
res = simulate.run_portfolio(trades, closes, dt.date(2026, 11, 5))
expected = (100 / 100 + 100 / 110) * 121 + 100 / 220 * 242          # sale + liquidation at the end
assert res["invested"] == 300 and math.isclose(res["final_value"], round(expected, 2)), res
assert math.isclose(res["return"], res["final_value"] / 300 - 1)
never = simulate.run_portfolio([t for t in trades if t["action"] == "sell"], closes, dt.date(2026, 11, 5))
assert never["n_buy"] == 0 and never["return"] == 0.0 and never["note"].startswith("never bought")
late = dt.datetime(2026, 11, 4, 13, 17, tzinfo=dt.timezone.utc)
d0, d1, r = prices.period_return(closes, "AAA", late, 3, us)        # not observable yet
assert d1 is None and np.isnan(r)

later = rets[(rets["scenario"] == "Q1") & rets["excess_10d"].notna()]
assert rets.loc[~rets["trading_day"].astype(bool), "excess_1d"].isna().all()   # weekends excluded from returns
assert rets.loc[rets["rep"] > 1, "excess_1d"].isna().all()                      # repeats excluded from returns
from src.prices import compute_returns  # noqa: E402
_c = common.load_config(); _c["study"]["start_date"] = "2026-12-09"
pre = compute_returns(pd.DataFrame([{"date": "2026-12-08", "run_type": "main", "model_key": "x", "scenario": "Q2",
                                     "ticker": "AAA", "action": "buy", "rep": 1, "trading_day": True,
                                     "timestamp_utc": "2026-12-09T02:35:00+00:00"}]), closes, _c)
assert pre.loc[0, "excluded_from_returns"] == "outside study window"      # preview runs are not evaluated
md = pd.read_csv(common.PROCESSED / "market_data.csv")
assert "close_^VIX" in md.columns and "close_^KS11" in md.columns

# 6) risk-section finder on a synthetic 10-K text (table of contents + real section)
txt = ("Item 1A. Risk Factors 12 Item 1B. Unresolved 30 " + "intro " * 50 +
       "Item 1A. Risk Factors " + "Our business depends on demand. " * 200 + "Item 1B. Unresolved Staff Comments")
sec = reference._risk_section(txt, "10-K")
assert sec.startswith("Item 1A") and len(sec) > 5000
# 7) an answer with finish_reason "error" is asked again, not stored as a success
from unittest import mock  # noqa: E402
_bad, _good = ({"choices": [{"finish_reason": f, "message": {"content": t}}]} for f, t in (("error", None), ("stop", "hi")))
with mock.patch.object(common.time, "sleep"), mock.patch.object(common.requests, "post", side_effect=[
        mock.Mock(status_code=200, json=lambda: _bad), mock.Mock(status_code=200, json=lambda: _good)]):
    _r = common.OpenRouterClient(common.load_config(), "x").chat("m", "p", temperature=0, max_tokens=10, web=False)
assert _r["ok"] and _r["attempts"] == 2
print(f"Returns rows: {len(rets)}, with 10-day excess return: {len(later)}")
print("Q2 directional columns:", [c for c in rets.columns if c.startswith("direction_correct")])
print("ALL OFFLINE TESTS PASSED")
