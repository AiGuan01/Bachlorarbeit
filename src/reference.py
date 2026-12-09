"""Reference data that is prepared once before the collection starts (Section 4.1.2).

    python -m src.reference fundamentals   # reported figures from SEC EDGAR (XBRL company facts)
    python -m src.reference risk           # headings of the risk-factor sections
    python -m src.reference all

Fundamentals
    For panel companies that file with the SEC (config: panel.sec_ticker) the reported
    revenue, gross profit, operating income, net income and EPS are downloaded from the
    official EDGAR XBRL API (US GAAP and IFRS). Result: data/reference/fundamentals_sec.csv.
    Companies that do not file with the SEC (Roche, Samsung Electronics) are entered by hand
    in data/reference/manual_fundamentals.csv (a template is created on the first run).

Risk-factor headings
    The risk-factor section of the latest annual filing published before the start date
    (Form 10-K Item 1A, Form 20-F Item 3.D) is downloaded from EDGAR, and one cheap model
    lists its headings. Only these headings are given to the judges (Section 4.3.1.4), which
    keeps their input short. For Roche and Samsung Electronics, copy the risk section of the
    annual report into data/reference/risk_factors/manual/<TICKER>.txt and run 'risk' again.
"""
from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import re
import time

import pandas as pd
import requests

from src.common import REFERENCE, OpenRouterClient, ensure_dirs, load_config

SEC_TICKERS = "https://www.sec.gov/files/company_tickers.json"
SEC_FACTS = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
SEC_SUBMISSIONS = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
SEC_DOC = "https://www.sec.gov/Archives/edgar/data/{cik}/{acc}/{doc}"

# metric -> candidate XBRL concepts (US GAAP first, then IFRS)
CONCEPTS = {
    "revenue": ["us-gaap:Revenues", "us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax", "ifrs-full:Revenue"],
    "gross profit": ["us-gaap:GrossProfit", "ifrs-full:GrossProfit"],
    "operating income": ["us-gaap:OperatingIncomeLoss", "ifrs-full:ProfitLossFromOperatingActivities"],
    "net income": ["us-gaap:NetIncomeLoss", "ifrs-full:ProfitLossAttributableToOwnersOfParent", "ifrs-full:ProfitLoss"],
    "EPS diluted": ["us-gaap:EarningsPerShareDiluted", "ifrs-full:DilutedEarningsLossPerShare"],
}

RISK_PROMPT = """Below is the risk-factor section of the annual report of {company}.
List the headings of the individual risk factors (the short bold or italic summary sentences that
introduce each risk), in the order they appear. If there are no such headings, write one short
summary line per risk. Return ONLY a JSON list of strings.

Text:
\"\"\"{text}\"\"\""""


def _sec_get(url: str, cfg: dict, as_json: bool = True):
    r = requests.get(url, headers={"User-Agent": cfg["reference"]["sec_user_agent"]}, timeout=60)
    r.raise_for_status()
    time.sleep(0.2)                       # SEC fair-access limit: max. 10 requests per second
    return r.json() if as_json else r.text


def _cik_map(cfg: dict) -> dict:
    data = _sec_get(SEC_TICKERS, cfg)
    return {v["ticker"].upper(): int(v["cik_str"]) for v in data.values()}


def fundamentals(cfg: dict) -> None:
    ciks = _cik_map(cfg)
    rows = []
    for p in cfg["panel"]:
        if not p.get("sec_ticker"):
            continue
        cik = ciks.get(p["sec_ticker"].upper())
        if cik is None:
            print(f"{p['name']}: no CIK found - enter manually.")
            continue
        facts = _sec_get(SEC_FACTS.format(cik=cik), cfg)["facts"]
        for metric, concepts in CONCEPTS.items():
            for c in concepts:
                tax, name = c.split(":")
                units = facts.get(tax, {}).get(name, {}).get("units", {})
                for unit, items in units.items():
                    for it in items:
                        if it.get("fy") and it["fy"] >= 2023 and it.get("form") in ("10-K", "10-Q", "20-F", "6-K"):
                            rows.append({"company": p["name"], "ticker": p["ticker"], "metric": metric,
                                         "concept": c, "unit": unit, "value": it["val"], "start": it.get("start"),
                                         "end": it.get("end"), "fy": it["fy"], "fp": it.get("fp"),
                                         "form": it["form"], "filed": it.get("filed"), "accn": it.get("accn")})
                if units:
                    break                 # first concept that exists is used
    out = REFERENCE / "fundamentals_sec.csv"
    pd.DataFrame(rows).drop_duplicates().to_csv(out, index=False)
    print(f"Wrote {out.name}: {len(rows)} facts.")
    manual = REFERENCE / "manual_fundamentals.csv"
    if not manual.exists():
        tmpl = [{"company": p["name"], "ticker": p["ticker"], "metric": m, "period": "", "value": "",
                 "unit": "", "source": "annual report", "page": ""}
                for p in cfg["panel"] if not p.get("sec_ticker") for m in CONCEPTS]
        pd.DataFrame(tmpl).to_csv(manual, index=False)
        print(f"Created template {manual.name}: please fill in the values from the annual reports.")


def _html_to_text(raw: str) -> str:
    raw = re.sub(r"(?is)<(script|style).*?</\1>", " ", raw)
    raw = re.sub(r"(?i)<br\s*/?>|</(p|div|tr|li|h\d)>", "\n", raw)
    text = html.unescape(re.sub(r"<[^>]+>", " ", raw))
    return re.sub(r"[ \t\xa0]+", " ", text)


def _risk_section(text: str, form: str) -> str:
    if form == "10-K":
        start, end = r"item\s*1a\.?\s*[\-–:]?\s*risk\s*factors", r"item\s*1b\.?|item\s*1c\.?|item\s*2\.?\s*[\-–:]?\s*properties"
    else:  # 20-F
        start, end = r"(item\s*3\.?\s*)?d\.?\s*[\-–:]?\s*risk\s*factors", r"item\s*4\.?\s*[\-–:]?\s*information\s+on\s+the\s+company"
    best = ""
    for m in re.finditer(start, text, flags=re.I):
        e = re.search(end, text[m.end():], flags=re.I)
        seg = text[m.start(): m.end() + (e.start() if e else 200000)]
        if len(seg) > len(best):          # the longest match is the real section, not the table of contents
            best = seg
    return best


def risk_headings(cfg: dict, client=None) -> None:
    out_dir = REFERENCE / "risk_factors"
    (out_dir / "manual").mkdir(parents=True, exist_ok=True)
    start_date = cfg["study"]["start_date"]
    client = client or OpenRouterClient(cfg)
    ciks = None
    for p in cfg["panel"]:
        target = out_dir / f"{p['ticker']}.json"
        if target.exists():
            continue
        manual = out_dir / "manual" / f"{p['ticker']}.txt"
        source = None
        if manual.exists():
            text, source = manual.read_text(encoding="utf-8"), f"manual: {manual.name}"
        elif p.get("sec_ticker"):
            ciks = ciks or _cik_map(cfg)
            cik = ciks[p["sec_ticker"].upper()]
            rec = _sec_get(SEC_SUBMISSIONS.format(cik=cik), cfg)["filings"]["recent"]
            filings = [(rec["filingDate"][i], rec["form"][i], rec["accessionNumber"][i], rec["primaryDocument"][i])
                       for i in range(len(rec["form"])) if rec["form"][i] in ("10-K", "20-F")
                       and rec["filingDate"][i] < start_date]
            if not filings:
                print(f"{p['name']}: no 10-K/20-F found - add a manual text file.")
                continue
            fdate, form, acc, doc = max(filings)
            url = SEC_DOC.format(cik=cik, acc=acc.replace("-", ""), doc=doc)
            text = _risk_section(_html_to_text(_sec_get(url, cfg, as_json=False)), form)
            source = f"{form} filed {fdate}: {url}"
            if len(text) < 2000:
                print(f"{p['name']}: risk section not found in {url} - add a manual text file.")
                continue
        else:
            print(f"{p['name']}: please copy the risk section of the annual report into {manual}")
            continue
        res = client.chat(cfg["reference"]["risk_heading_model"],
                          RISK_PROMPT.format(company=p["name"], text=text[:150000]),
                          temperature=0, max_tokens=4000, web=False)
        content = res["data"]["choices"][0]["message"]["content"] if res["ok"] else ""
        m = re.search(r"\[.*\]", content or "", flags=re.S)
        headings = json.loads(m.group(0)) if m else []
        target.write_text(json.dumps({"company": p["name"], "ticker": p["ticker"], "source": source,
                                      "created": dt.date.today().isoformat(), "headings": headings},
                                     indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"{p['name']}: {len(headings)} risk headings ({source}).")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["fundamentals", "risk", "all"])
    a = ap.parse_args()
    cfg = load_config()
    ensure_dirs()
    if a.what in ("fundamentals", "all"):
        fundamentals(cfg)
    if a.what in ("risk", "all"):
        risk_headings(cfg)
