"""Unit tests for conservative historical headline retrieval exports."""
from datetime import date, datetime, timezone
from zoneinfo import ZoneInfo

from scripts.export_historical_headlines import headline_record


def test_headline_with_date_only_is_available_after_source_day():
    data = {
        "Date": "2023-04-03T00:00:00+00:00",
        "Article_title": "NVIDIA announces updated product lineup",
        "Stock_symbol": "NVDA",
        "Url": "https://example.org/real-original-location",
        "Publisher": "Example source",
    }
    record = headline_record(data, date(2023, 1, 1), date(2023, 12, 31))
    assert record["evidence_type"] == "headline_only"
    assert record["text"].startswith("HEADLINE ONLY")
    assert record["tickers"] == ["NVDA"]
    assert datetime.fromisoformat(record["available_at_utc"]).astimezone(
        ZoneInfo("America/New_York")
    ).date() == date(2023, 4, 3)
    cutoff = datetime(2023, 4, 3, 0, 0, tzinfo=ZoneInfo("America/New_York"))
    assert datetime.fromisoformat(record["available_at_utc"]) > cutoff.astimezone(timezone.utc)


def test_bad_source_and_outside_date_rejected():
    obj = {
        "Date": "2023-04-03",
        "Article_title": "Headline",
        "Stock_symbol": "NVDA",
        "Url": "http://example.org/unsafe",
    }
    assert headline_record(obj, date(2023, 1, 1), date(2023, 12, 31)) is None
    obj["Url"] = "https://example.org/article"
    assert headline_record(obj, date(2023, 5, 1), date(2023, 12, 31)) is None
