"""Merge historical news for the V6 stock universe."""
import csv
import hashlib
import json
import sqlite3
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("data/raw/news_v6")
OUT = Path("data/processed/v6_multimodal")
OUT.mkdir(parents=True, exist_ok=True)

SOURCES = [
    ROOT / "all_external_selected.csv",
    ROOT / "nasdaq_selected.csv",
]

TICKERS = {
    p.stem.upper()
    for p in Path("data/raw/market_v6").glob("*.csv")
}

DB = OUT / "news_merge.sqlite"
MERGED = OUT / "merged_news_125stocks.csv"
REPORT = OUT / "news_coverage_report.json"

csv.field_size_limit(32 * 1024 * 1024)

conn = sqlite3.connect(DB)
conn.execute("""
CREATE TABLE IF NOT EXISTS articles (
    article_key TEXT PRIMARY KEY,
    Date TEXT NOT NULL,
    Article_title TEXT NOT NULL,
    Stock_symbol TEXT NOT NULL,
    Url TEXT NOT NULL,
    Publisher TEXT NOT NULL,
    Source TEXT NOT NULL
)
""")

# Rebuild from the two source files every time.
conn.execute("DELETE FROM articles")

scanned = Counter()
inserted = Counter()
duplicates = Counter()
rejected = Counter()

for source in SOURCES:
    if not source.exists():
        raise FileNotFoundError(source)

    with source.open(
        "r", encoding="utf-8-sig", newline=""
    ) as f:
        reader = csv.DictReader(f)

        required = {
            "Date", "Article_title", "Stock_symbol",
            "Url", "Publisher"
        }
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Unexpected columns in {source}")

        for row in reader:
            scanned[source.name] += 1

            ticker = row["Stock_symbol"].strip().upper()
            if ticker == "SQ":
                ticker = "XYZ"

            if ticker not in TICKERS:
                rejected["unknown_ticker"] += 1
                continue

            title = row["Article_title"].strip()
            raw_date = row["Date"].strip()
            url = row["Url"].strip()
            publisher = row["Publisher"].strip()

            if not title or not raw_date:
                rejected["missing_title_or_date"] += 1
                continue

            try:
                published = datetime.strptime(
                    raw_date, "%Y-%m-%d %H:%M:%S UTC"
                ).replace(tzinfo=timezone.utc)
            except ValueError:
                rejected["invalid_timestamp"] += 1
                continue

            if not (
                datetime(2010, 1, 1, tzinfo=timezone.utc)
                <= published
                <= datetime(2026, 11, 26, tzinfo=timezone.utc)
            ):
                rejected["outside_date_range"] += 1
                continue

            timestamp = published.isoformat()
            identity = (
                url.lower()
                if url
                else timestamp + "|" + title.casefold()
            )

            key = hashlib.sha256(
                json.dumps(
                    [ticker, identity],
                    ensure_ascii=False
                ).encode("utf-8")
            ).hexdigest()

            cursor = conn.execute(
                """INSERT OR IGNORE INTO articles
                VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    key, timestamp, title, ticker,
                    url, publisher, source.name
                ),
            )

            if cursor.rowcount == 1:
                inserted[source.name] += 1
            else:
                duplicates[source.name] += 1

    conn.commit()

with MERGED.open("w", encoding="utf-8", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "Date", "Article_title", "Stock_symbol",
        "Url", "Publisher", "Source", "article_key"
    ])

    for row in conn.execute("""
        SELECT Date, Article_title, Stock_symbol,
               Url, Publisher, Source, article_key
        FROM articles
        ORDER BY Date, Stock_symbol, article_key
    """):
        writer.writerow(row)

by_year = dict(conn.execute("""
    SELECT substr(Date,1,4), COUNT(*)
    FROM articles
    GROUP BY substr(Date,1,4)
""").fetchall())

by_ticker = dict(conn.execute("""
    SELECT Stock_symbol, COUNT(*)
    FROM articles
    GROUP BY Stock_symbol
""").fetchall())

unique = conn.execute(
    "SELECT COUNT(*) FROM articles"
).fetchone()[0]

report = {
    "source_rows": dict(scanned),
    "inserted_by_source": dict(inserted),
    "duplicate_rows": dict(duplicates),
    "rejected": dict(rejected),
    "unique_ticker_article_records": unique,
    "tickers_with_news": len(by_ticker),
    "market_tickers": len(TICKERS),
    "by_year": by_year,
    "by_ticker": by_ticker,
    "timestamp_timezone": "UTC",
    "ticker_aliases": {"SQ": "XYZ"},
}

REPORT.write_text(json.dumps(report, indent=2))
conn.close()

print(json.dumps({
    k: v for k, v in report.items() if k != "by_ticker"
}, indent=2))
print("MERGED NEWS ARCHIVE COMPLETE")
print("Saved:", MERGED)
