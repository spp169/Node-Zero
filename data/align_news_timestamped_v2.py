import csv
import json
import os
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import exchange_calendars as xc
import numpy as np
import pandas as pd

ROOT = Path(os.environ["SCRATCH"]) / "node-zero"
NEWS = ROOT / "data/raw/news/merged_headlines.csv"
OLD = ROOT / "data/processed/multimodal/alignment_timestamped.json"
OUTPUT = ROOT / "data/processed/multimodal/alignment_timestamped_v2.json"
KEYS = ROOT / "data/processed/multimodal/finbert_article_keys.json"

MAX_HEADLINES = 16
LOOKBACK_DAYS = 7

calendar = xc.get_calendar("XNYS")

with OLD.open(encoding="utf-8") as f:
    old_records = json.load(f)

with KEYS.open(encoding="utf-8") as f:
    cached_keys = set(json.load(f))

news = defaultdict(list)

with NEWS.open(newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        ticker = row["Stock_symbol"].strip().upper()

        if ticker not in ("AAPL", "MSFT"):
            continue

        published = datetime.strptime(
            row["Date"], "%Y-%m-%d %H:%M:%S UTC"
        ).replace(tzinfo=timezone.utc)

        title = row["Article_title"].strip()
        if not title:
            continue

        article_id = (
            row.get("Url", "").strip()
            or f"{ticker}|{row['Date']}|{title}"
        )

        news[ticker].append({
            "id": article_id,
            "title": title,
            "published_utc": published.isoformat(),
            "_timestamp": published,
        })

for ticker in news:
    news[ticker].sort(key=lambda item: item["_timestamp"])

timestamps = {
    ticker: [item["_timestamp"] for item in items]
    for ticker, items in news.items()
}

records = []
missing = {}
counts = Counter()
changed = Counter()
early_closes = Counter()

for old in old_records:
    ticker = old["ticker"]
    day = old["input_end_date"]

    session = pd.Timestamp(day)

    if not calendar.is_session(session):
        raise ValueError(
            f"Market sample is not an NYSE trading session: {day}"
        )

    close = calendar.session_close(session)
    cutoff = close.to_pydatetime().astimezone(timezone.utc)
    start = cutoff - timedelta(days=LOOKBACK_DAYS)

    if close.tz_convert("America/New_York").hour < 16:
        early_closes[ticker] += 1

    times = timestamps[ticker]
    left = bisect_left(times, start)
    right = bisect_right(times, cutoff)

    chosen = news[ticker][left:right][-MAX_HEADLINES:]

    headlines = [
        {
            "id": article["id"],
            "title": article["title"],
            "published_utc": article["published_utc"],
        }
        for article in chosen
    ]

    for article in headlines:
        published = datetime.fromisoformat(article["published_utc"])
        assert start <= published <= cutoff

        key = json.dumps(
            [ticker, article["id"]],
            ensure_ascii=False
        )

        if key not in cached_keys:
            missing[key] = article

    record = {
        **old,
        "cutoff_utc": cutoff.isoformat(),
        "has_news": bool(headlines),
        "headlines": headlines,
    }

    records.append(record)
    counts[old["split"]] += 1

    old_ids = [a["id"] for a in old["headlines"]]
    new_ids = [a["id"] for a in headlines]

    if old_ids != new_ids:
        changed[old["split"]] += 1

assert len(records) == len(old_records) == 792

with OUTPUT.open("w", encoding="utf-8") as f:
    json.dump(records, f, indent=2)

print("Calendar:", "XNYS")
print("Total samples:", len(records))

for split in ("train", "val", "test"):
    print(
        f"{split}: {counts[split]} samples, "
        f"{changed[split]} with changed headline selections"
    )

print("Early-close samples:", sum(early_closes.values()))
print("New articles requiring FinBERT:", len(missing))
print("Saved:", OUTPUT)
print("NYSE timestamp alignment v2 PASSED")
