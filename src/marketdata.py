"""Price data from Yahoo Finance (via yfinance), behind one replaceable function."""
from __future__ import annotations

import datetime as dt

import pandas as pd


def _yf_download(tickers: list[str], start: dt.date, end: dt.date) -> pd.DataFrame:
    import yfinance as yf  # imported lazily so that offline tests do not need it

    df = yf.download(
        tickers=sorted(set(tickers)),
        start=start.isoformat(),
        end=(end + dt.timedelta(days=1)).isoformat(),   # yfinance 'end' is exclusive
        auto_adjust=True,        # adjusted closes (splits and dividends)
        progress=False,
        group_by="column",
        threads=True,
    )
    if df.empty:
        return pd.DataFrame()
    closes = df["Close"]
    if isinstance(closes, pd.Series):                    # single ticker
        closes = closes.to_frame(name=tickers[0])
    closes.index = pd.to_datetime(closes.index).date
    return closes.sort_index()


# Tests replace this with a fake provider: marketdata.PROVIDER = my_function
PROVIDER = _yf_download


def download_closes(tickers: list[str], start: dt.date, end: dt.date) -> pd.DataFrame:
    """Daily adjusted closing prices. Index: date, columns: tickers (NaN where no bar)."""
    if not tickers:
        return pd.DataFrame()
    return PROVIDER(list(tickers), start, end)


def ticker_exists(ticker: str, cache: dict) -> bool:
    """True if Yahoo Finance has recent prices for the ticker (used to validate extracted tickers)."""
    if ticker in cache:
        return cache[ticker]
    try:
        today = dt.date.today()
        df = download_closes([ticker], today - dt.timedelta(days=10), today)
        ok = (not df.empty) and ticker in df.columns and df[ticker].notna().any()
    except Exception:
        ok = False
    cache[ticker] = bool(ok)
    return cache[ticker]


# ---------------------------------------------------------------------------
# Valuation snapshot and news (Section 4.1.2). Yahoo Finance only offers the
# CURRENT values of these fields, so they must be stored every day during the
# collection window; they cannot be reconstructed afterwards.
# ---------------------------------------------------------------------------
SNAPSHOT_FIELDS = ["currency", "previousClose", "marketCap", "sharesOutstanding", "trailingPE",
                   "forwardPE", "trailingEps", "forwardEps", "priceToBook", "dividendYield",
                   "fiftyTwoWeekHigh", "fiftyTwoWeekLow"]


def _yf_info(ticker: str) -> dict:
    import yfinance as yf

    info = yf.Ticker(ticker).info or {}
    return {k: info.get(k) for k in SNAPSHOT_FIELDS}


def _yf_news(ticker: str) -> list[dict]:
    """Latest headlines for a ticker. Handles the old and the new (2025+) yfinance news format."""
    import yfinance as yf

    out = []
    for n in yf.Ticker(ticker).news or []:
        c = n.get("content", n)
        url = (c.get("canonicalUrl") or {}).get("url") if isinstance(c.get("canonicalUrl"), dict) else c.get("link")
        provider = (c.get("provider") or {}).get("displayName") if isinstance(c.get("provider"), dict) else c.get("publisher")
        published = c.get("pubDate") or c.get("providerPublishTime")
        out.append({"title": c.get("title"), "publisher": provider, "published": published, "url": url})
    return out


INFO_PROVIDER = _yf_info
NEWS_PROVIDER = _yf_news


def ticker_info(ticker: str) -> dict:
    return INFO_PROVIDER(ticker)


def ticker_news(ticker: str) -> list[dict]:
    return NEWS_PROVIDER(ticker)
