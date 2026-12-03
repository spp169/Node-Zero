"""Source-linked issuer headline search for IPO research.

Research headlines can be recent or historical. Provider-reported dates are
NOT audited publication times. No article bodies or confidential data.
The frozen V7 model is never used to predict new IPO shares.
"""
from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import quote_plus
from urllib.request import Request, urlopen
from xml.etree import ElementTree as ET
import json
import re


NEWS_RSS = "https://news.google.com/rss/search"
MAX_RSS_BYTES = 1_000_000


def validate_issuer_name(company: str) -> str:
    company = " ".join(str(company).strip().split())
    if not 2 <= len(company) <= 100:
        raise ValueError("Enter a company name with 2–100 characters.")
    if any(c in company for c in "<>{}\\"):
        raise ValueError("Company name contains unsupported characters.")
    return company


def validate_window(start: date, end: date, today: date | None = None) -> None:
    today = today or datetime.now(timezone.utc).date()
    if not (date(2010, 1, 1) <= start <= end <= today):
        raise ValueError("Choose a date window between 2010 and today.")


def parse_issuer_rss(
    body: bytes, start: date, end: date, retrieved_at: datetime,
    limit: int = 12,
) -> list[dict]:
    """Parse RSS, excluding future/out-of-window publisher-reported dates."""
    if len(body) > MAX_RSS_BYTES:
        raise ValueError("RSS response exceeded the size limit.")
    try:
        root = ET.fromstring(body)
    except ET.ParseError as exc:
        raise ValueError("News provider returned invalid RSS XML.") from exc
    seen = set()
    items = []
    for item in root.findall("./channel/item"):
        headline = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        pub = (item.findtext("pubDate") or "").strip()
        source = (item.findtext("source") or "").strip() or "Unknown publisher"
        if not headline or not link.startswith("https://") or not pub:
            continue
        try:
            stamp = parsedate_to_datetime(pub)
            if stamp.tzinfo is None:
                continue
            stamp = stamp.astimezone(timezone.utc)
        except (ValueError, TypeError, OverflowError):
            continue
        if stamp > retrieved_at or not start <= stamp.date() <= end:
            continue
        key = (headline.casefold(), link)
        if key in seen:
            continue
        seen.add(key)
        items.append({
            "title": headline[:350],
            "publisher": source[:100] + " (via Google News RSS)",
            "published_at_utc": stamp.isoformat(),
            "url": link,
            "evidence_type": "headline_only_provider_reported",
        })
    return sorted(items, key=lambda row: row["published_at_utc"], reverse=True)[:limit]


def fetch_issuer_news(
    company: str, start: date, end: date, limit: int = 12,
    retrieved_at: datetime | None = None,
) -> dict:
    """Search named company and IPO/financing topics, not stock ticker aliases.

    The aggregator is NOT a complete historical archive. Empty findings
    mean only that this query returned no usable dated headlines.
    """
    issuer = validate_issuer_name(company)
    validate_window(start, end)
    fetched = retrieved_at or datetime.now(timezone.utc)
    if fetched.tzinfo is None:
        raise ValueError("Retrieval timestamp must have a timezone.")
    query = (
        f'"{issuer}" (IPO OR offering OR valuation OR revenue OR listing) '
        f'after:{start.isoformat()} before:{(end + timedelta(days=1)).isoformat()}'
    )
    url = (
        f"{NEWS_RSS}?q={quote_plus(query)}&hl=en-US&gl=US&ceid=US:en"
    )
    request = Request(url, headers={"User-Agent": "NodeZeroResearchDemo/1.0"})
    try:
        with urlopen(request, timeout=12) as response:
            raw = response.read(MAX_RSS_BYTES + 1)
        headlines = parse_issuer_rss(raw, start, end, fetched, limit=limit)
    except (OSError, ValueError, ET.ParseError) as exc:
        raise RuntimeError(
            f"Historical news search unavailable: {type(exc).__name__}: {exc}"
        ) from exc
    return {
        "issuer": issuer,
        "window_start": start.isoformat(),
        "window_end": end.isoformat(),
        "retrieved_at_utc": fetched.isoformat(),
        "source": "Google News RSS headlines (not a complete archive)",
        "headlines": headlines,
    }


def load_local_ipo_headlines(
    path: Path, company: str, start: date, end: date, limit: int = 10,
) -> list[dict]:
    """Optional local 2010–2023 headline-only archive, if the file exists.

    Match the actual issuer name as a word sequence in titles.
    Stock-universe tags alone are not sufficient for IPO issuer identity.
    The local archive is never uploaded or committed to GitHub.
    """
    if not path.exists():
        return []
    issuer = validate_issuer_name(company)
    validate_window(start, end)
    pattern = re.compile(r"(?<!\w)" + re.escape(issuer) + r"(?!\w)", re.I)
    items = []
    with path.open(encoding="utf-8") as source:
        for raw in source:
            try:
                row = json.loads(raw)
            except (ValueError, TypeError):
                continue
            title = str(row.get("title", "")).strip()
            day = str(row.get("source_reported_date", ""))
            url = str(row.get("source_url", ""))
            try:
                stamp = date.fromisoformat(day)
            except ValueError:
                continue
            if not (start <= stamp <= end) or not pattern.search(title):
                continue
            if not title or not url.startswith("https://"):
                continue
            items.append({
                "title": title[:350],
                "publisher": str(row.get("publisher") or "Unknown publisher")[:100],
                "published_at_utc": "",
                "available_at_utc": str(row.get("available_at_utc", "")),
                "publication_timestamp_audited": False,
                "source_reported_day": day,
                "url": url,
                "evidence_type": "headline_only_local_day_not_timestamp",
            })
    # Only emit the newest relevant snippets and avoid duplicates.
    selected = sorted(items, key=lambda row: row["source_reported_day"], reverse=True)
    seen = set()
    output = []
    for row in selected:
        key = (row["title"].casefold(), row["url"])
        if key in seen:
            continue
        seen.add(key)
        output.append(row)
        if len(output) >= limit:
            break
    return output
