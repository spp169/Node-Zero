"""IPO issuer-news coverage without performing external network requests."""
import json
from datetime import date, datetime, timezone

import pytest

from scripts.ipo_news_research import (
    fetch_issuer_news, load_local_ipo_headlines,
    parse_issuer_rss, validate_issuer_name, validate_window,
)


def test_issuer_accepts_company_name_not_only_stock_ticker():
    assert validate_issuer_name("  Anthropic   Inc  ") == "Anthropic Inc"
    with pytest.raises(ValueError):
        validate_issuer_name(" ")
    with pytest.raises(ValueError):
        validate_issuer_name("<script>")


def test_historical_news_window_rejects_future_dates():
    validate_window(date(2024, 1, 1), date(2024, 2, 1), date(2026, 12, 1))
    with pytest.raises(ValueError):
        validate_window(date(2026, 12, 2), date(2026, 12, 5), date(2026, 12, 1))
    with pytest.raises(ValueError):
        validate_window(date(2025, 2, 1), date(2024, 2, 1), date(2026, 12, 1))


def test_google_news_rss_uses_reported_source_dates():
    xml = b"""<rss><channel>
    <item><title>Example IPO price discussion</title>
      <link>https://news.google.com/rss/articles/1</link>
      <pubDate>Mon, 30 Nov 2026 15:00:00 GMT</pubDate>
      <source>Sample Publisher</source></item>
    <item><title>Undated report</title>
      <link>https://news.google.com/rss/articles/2</link></item>
    <item><title>Future report</title>
      <link>https://news.google.com/rss/articles/3</link>
      <pubDate>Wed, 02 Dec 2026 15:00:00 GMT</pubDate></item>
    </channel></rss>"""
    captured = datetime(2026, 12, 1, 16, tzinfo=timezone.utc)
    result = parse_issuer_rss(
        xml, date(2026, 11, 1), date(2026, 12, 1), captured,
    )
    assert len(result) == 1
    assert result[0]["title"] == "Example IPO price discussion"
    assert "Sample Publisher" in result[0]["publisher"]


def test_archive_issuer_search_matches_words_not_ticker_tags(tmp_path):
    rows = [
        {"title": "Anthropic announces IPO progress",
         "source_reported_date": "2023-11-01",
         "source_url": "https://example.com/1",
         "publisher": "Sample", "available_at_utc": "2023-11-02T05:00:00+00:00"},
        {"title": "Notanthropic IPO is not the same issuer",
         "source_reported_date": "2023-11-02",
         "source_url": "https://example.com/2",
         "publisher": "Other", "available_at_utc": "2023-11-03T05:00:00+00:00"},
    ]
    path = tmp_path / "research_documents.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows))
    result = load_local_ipo_headlines(
        path, "Anthropic", date(2023, 1, 1), date(2023, 12, 31),
    )
    assert [x["title"] for x in result] == ["Anthropic announces IPO progress"]
    assert result[0]["published_at_utc"] == ""
    assert result[0]["available_at_utc"].startswith("2023-11-02")
    assert result[0]["evidence_type"] == "headline_only_local_day_not_timestamp"


def test_issuer_google_query_is_date_bounded(monkeypatch):
    import scripts.ipo_news_research as mod

    class FakeResponse:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def read(self, *args):
            return b"<rss><channel></channel></rss>"

    def fake_urlopen(request, timeout):
        assert "news.google.com/rss/search?" in request.full_url
        assert "after%3A2025-01-01" in request.full_url
        assert "before%3A2025-02-01" in request.full_url
        return FakeResponse()

    monkeypatch.setattr(mod, "urlopen", fake_urlopen)
    result = fetch_issuer_news(
        "Anthropic", date(2025, 1, 1), date(2025, 1, 31),
        retrieved_at=datetime(2026, 12, 1, 18, tzinfo=timezone.utc),
    )
    assert result["headlines"] == []
    assert "complete archive" in result["source"]
