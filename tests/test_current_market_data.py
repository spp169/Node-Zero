"""Network-free tests for current, dated market research parsing."""
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from scripts.current_market_data import (
    validate_ticker, compute_market_metrics, normalize_news,
)


def test_valid_ticker_and_bad_symbols():
    assert validate_ticker(" nvda ") == "NVDA"
    assert validate_ticker("BRK-B") == "BRK-B"
    with pytest.raises(ValueError):
        validate_ticker("<script>")


def test_price_metrics_are_observations_not_forecasts():
    df = pd.DataFrame(
        {"Close": [100.0 + i for i in range(30)]},
        index=pd.bdate_range("2026-10-01", periods=30),
    )
    result = compute_market_metrics(df, "NVDA")
    assert result["n_sessions"] == 30
    assert result["last_adjusted_close"] == 129.0
    assert result["observed_5_session_change_pct"] == pytest.approx(
        (129 / 124 - 1) * 100
    )
    assert result["observed_20_session_change_pct"] == pytest.approx(
        (129 / 109 - 1) * 100
    )
    assert len(result["chart"]) == 30
    assert "prediction" not in result


def test_news_normalization_rejects_future_and_unsourced_entries():
    stamp = datetime(2026, 11, 30, 21, 0, tzinfo=timezone.utc)
    past = (stamp - timedelta(hours=7)).isoformat()
    later = (stamp + timedelta(hours=1)).isoformat()
    articles = [
        {"content": {
            "title": "A dated source-linked headline",
            "pubDate": past,
            "provider": {"displayName": "Example Publisher"},
            "clickThroughUrl": {"url": "https://example.org/article"},
        }},
        {"content": {
            "title": "Fake future headline",
            "pubDate": later,
            "clickThroughUrl": {"url": "https://example.org/future"},
        }},
        {"content": {"title": "No source URL", "pubDate": past}},
    ]
    result = normalize_news(articles, stamp)
    assert len(result) == 1
    assert result[0]["published_at_utc"] == past
    assert result[0]["title"] == "A dated source-linked headline"
    assert result[0]["publisher"] == "Example Publisher"

def test_google_rss_parse_keeps_source_and_date():
    from scripts.current_market_data import parse_google_news_rss
    now = datetime(2026, 11, 30, 21, 0, tzinfo=timezone.utc)
    rss = b"""<?xml version="1.0"?>
    <rss version="2.0"><channel>
      <item><title>Company earnings event</title>
      <link>https://news.google.com/rss/articles/sample</link>
      <pubDate>Mon, 30 Nov 2026 15:00:00 GMT</pubDate>
      <source>Example Publisher</source></item>
      <item><title>Future-dated story</title>
      <link>https://news.google.com/rss/articles/future</link>
      <pubDate>Tue, 01 Dec 2026 15:00:00 GMT</pubDate></item>
    </channel></rss>"""
    rows = parse_google_news_rss(rss, now)
    assert len(rows) == 1
    assert rows[0]["title"] == "Company earnings event"
    assert "Google News RSS" in rows[0]["publisher"]
    assert rows[0]["evidence_type"] == "headline_only_aggregator_link"
