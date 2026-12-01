"""On-demand, timestamped PUBLIC market-research snapshot.

Fetch only when the local Streamlit user requests it. The frozen V7 model
is NOT involved. Yahoo Finance data via yfinance may be delayed or unavailable.
This does not connect to a broker or place orders.
"""
from __future__ import annotations

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import quote_plus
from urllib.request import Request, urlopen
from xml.etree import ElementTree as ET
import math
import re

import pandas as pd


def validate_ticker(ticker: str) -> str:
    ticker = str(ticker).strip().upper()
    if not re.fullmatch(r"[A-Z][A-Z0-9.\-]{0,9}", ticker):
        raise ValueError("Enter a stock ticker using 1–10 letters, numbers, dots or hyphens.")
    return ticker


def _pct_change(values, sessions: int) -> float | None:
    if len(values) <= sessions:
        return None
    start = float(values.iloc[-sessions - 1])
    end = float(values.iloc[-1])
    if start <= 0 or not math.isfinite(end):
        return None
    return (end / start - 1.0) * 100.0


def compute_market_metrics(prices: pd.DataFrame, ticker: str) -> dict:
    """Compute descriptive, not predictive, comparable adjusted-close metrics."""
    if prices.empty or "Close" not in prices:
        raise ValueError(f"No adjusted closing-price history for {ticker}.")
    close = pd.to_numeric(prices["Close"], errors="coerce").dropna()
    close = close[close > 0].sort_index()
    if len(close) < 6:
        raise ValueError(f"Insufficient daily price history for {ticker}.")
    daily = close.pct_change().dropna()
    trailing = daily.tail(20)
    volatility = (
        float(trailing.std(ddof=1) * math.sqrt(252) * 100)
        if len(trailing) >= 10 else None
    )
    return {
        "ticker": ticker,
        "bar_date": str(pd.Timestamp(close.index[-1]).date()),
        "last_adjusted_close": round(float(close.iloc[-1]), 4),
        "observed_5_session_change_pct": _pct_change(close, 5),
        "observed_20_session_change_pct": _pct_change(close, 20),
        "observed_20_session_annualized_volatility_pct": volatility,
        "observed_20_session_average_close": (
            float(close.tail(20).mean()) if len(close) >= 20 else None
        ),
        "n_sessions": len(close),
        "chart": [
            {"date": str(pd.Timestamp(index).date()), "adjusted_close": float(value)}
            for index, value in close.items()
        ],
    }


def normalize_news(news: list, retrieved_at: datetime) -> list[dict]:
    """Keep only dated clickable headlines; omit untimestamped articles."""
    observed = []
    seen = set()
    for item in news or []:
        if not isinstance(item, dict):
            continue
        d = item.get("content") or item
        title = str(d.get("title") or "").strip()
        provider = d.get("provider") or ""
        if isinstance(provider, dict):
            provider = provider.get("displayName") or provider.get("name") or ""
        link = d.get("clickThroughUrl") or d.get("canonicalUrl") or d.get("link")
        if isinstance(link, dict):
            link = link.get("url")
        if not isinstance(link, str) or not link.startswith("https://"):
            continue
        published = d.get("pubDate") or d.get("providerPublishTime")
        try:
            if isinstance(published, (int, float)):
                stamp = datetime.fromtimestamp(published, tz=timezone.utc)
            elif isinstance(published, str):
                stamp = datetime.fromisoformat(published.replace("Z", "+00:00"))
                if stamp.tzinfo is None:
                    continue
                stamp = stamp.astimezone(timezone.utc)
            else:
                continue
        except (ValueError, OverflowError, OSError):
            continue
        if stamp > retrieved_at or (retrieved_at - stamp).days > 30:
            continue
        key = (title.lower(), link)
        if not title or key in seen:
            continue
        seen.add(key)
        observed.append({
            "title": title[:350],
            "publisher": str(provider)[:80] or "Publisher not supplied",
            "published_at_utc": stamp.isoformat(),
            "url": link,
            "evidence_type": "headline_only",
        })
    return sorted(observed, key=lambda x: x["published_at_utc"], reverse=True)[:12]


def parse_google_news_rss(xml: bytes, retrieved_at: datetime) -> list[dict]:
    """Parse source-reported RSS timestamps and aggregation URLs; no article text."""
    if len(xml) > 1_000_000:
        raise ValueError("RSS feed exceeds the permitted size.")
    root = ET.fromstring(xml)
    entries = []
    for item in root.findall("./channel/item"):
        title = (item.findtext("title") or "").strip()
        url = (item.findtext("link") or "").strip()
        pub = (item.findtext("pubDate") or "").strip()
        publisher_node = item.find("source")
        publisher = (
            publisher_node.text.strip() if
            publisher_node is not None and publisher_node.text else
            "Unknown news publisher"
        )
        if not title or not url.startswith("https://") or not pub:
            continue
        try:
            stamp = parsedate_to_datetime(pub).astimezone(timezone.utc)
        except (TypeError, ValueError, OverflowError):
            continue
        if stamp > retrieved_at or (retrieved_at - stamp).days > 30:
            continue
        entries.append({
            "title": title[:350],
            "publisher": f"{publisher} (via Google News RSS)",
            "published_at_utc": stamp.isoformat(),
            "url": url,
            "evidence_type": "headline_only_aggregator_link",
        })
    unique = {article["url"]: article for article in entries}
    return sorted(
        unique.values(), key=lambda x: x["published_at_utc"], reverse=True
    )[:12]


def fetch_google_news_rss(ticker: str, retrieved_at: datetime) -> list[dict]:
    """Best-effort fallback when Yahoo's news endpoint is unavailable."""
    symbol = validate_ticker(ticker)
    query = quote_plus(f"{symbol} stock market")
    url = (
        f"https://news.google.com/rss/search?q={query}"
        "&hl=en-US&gl=US&ceid=US:en"
    )
    request = Request(url, headers={"User-Agent": "NodeZeroResearchDemo/1.0"})
    with urlopen(request, timeout=10) as result:
        xml = result.read(1_000_001)
    return parse_google_news_rss(xml, retrieved_at)


def fetch_market_research(ticker: str) -> dict:
    """Fetch today's observable market context on demand via yfinance.

    User must have yfinance installed and internet connectivity on the
    machine running Streamlit; the dashboard cannot use NERSC compute
    nodes as a dependable live financial data API.
    """
    symbol = validate_ticker(ticker)
    try:
        import yfinance as yf
    except ImportError as exc:
        raise RuntimeError(
            "Optional yfinance dependency is missing. Install it in the "
            "Mac demo environment: python -m pip install -r requirements-research.txt"
        ) from exc

    fetched = datetime.now(timezone.utc)
    try:
        stock = yf.Ticker(symbol)
        prices = stock.history(period="3mo", interval="1d", auto_adjust=True)
        equity = compute_market_metrics(prices, symbol)
    except (ValueError, KeyError, TypeError) as exc:
        raise RuntimeError(f"Could not retrieve valid prices for {symbol}: {exc}") from exc
    except Exception as exc:
        raise RuntimeError(
            f"Market-data service unavailable for {symbol}: {type(exc).__name__}: {exc}"
        ) from exc

    spy = None
    benchmark_error = None
    try:
        spy = compute_market_metrics(
            yf.Ticker("SPY").history(
                period="3mo", interval="1d", auto_adjust=True
            ),
            "SPY",
        )
    except Exception as exc:
        benchmark_error = f"SPY benchmark unavailable: {type(exc).__name__}"

    qqq = None
    qqq_error = None
    try:
        qqq = compute_market_metrics(
            yf.Ticker("QQQ").history(
                period="3mo", interval="1d", auto_adjust=True
            ),
            "QQQ",
        )
    except Exception as exc:
        qqq_error = f"QQQ tech-sector proxy unavailable: {type(exc).__name__}"

    news = []
    news_error = None
    try:
        news = normalize_news(stock.get_news(count=20), fetched)
        if not news:
            news_error = "No recent, timestamped linked Yahoo headlines returned."
    except Exception as exc:
        news_error = f"Yahoo headline feed unavailable: {type(exc).__name__}."

    if not news:
        try:
            news = fetch_google_news_rss(symbol, fetched)
            if news:
                news_error = None
            else:
                news_error = "Neither Yahoo nor Google News RSS returned dated linked headlines."
        except Exception as exc:
            news_error = (
                (news_error or "Yahoo returned no valid dated headlines.")
                + f" Google News RSS fallback unavailable: {type(exc).__name__}."
            )

    return {
        "ticker": symbol,
        "retrieved_at_utc": fetched.isoformat(),
        "data_source": "Yahoo Finance via the third-party yfinance library",
        "price_type": "Adjusted daily closes; may be delayed; last bar may be incomplete",
        "stock": equity,
        "spy": spy,
        "benchmark_error": benchmark_error,
        "qqq": qqq,
        "qqq_error": qqq_error,
        "news": news,
        "news_error": news_error,
        "v7_prediction_available": False,
        "is_live_tick_feed": False,
    }
