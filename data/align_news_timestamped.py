import csv
import json
import os
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from datetime import datetime, timedelta, time, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

ROOT = Path(os.environ["SCRATCH"]) / "node-zero"
NEWS = ROOT / "data/raw/news/merged_headlines.csv"
MARKET = ROOT / "data/processed/market_test.npz"
OUTPUT = ROOT / "data/processed/multimodal/alignment_timestamped.json"

TICKERS = {0: "AAPL", 1: "MSFT"}
MAX_HEADLINES = 16
LOOKBACK_DAYS = 7
NY = ZoneInfo("America/New_York")

news = defaultdict(list)

with NEWS.open(newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        ticker = row["Stock_symbol"].strip().upper()
        if ticker not in TICKERS.values():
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
    news[ticker].sort(key=lambda x: x["_timestamp"])

timestamps = {
    ticker: [item["_timestamp"] for item in items]
    for ticker, items in news.items()
}

with np.load(MARKET, allow_pickle=False) as data:
    dates = data["dates"]
    stocks = data["stocks"]

records = []
counts = Counter()
news_counts = Counter()

for i in range(len(dates)):
    stock_id = int(stocks[i])

    if stock_id not in TICKERS:
        continue

    day = datetime.strptime(
        str(dates[i]), "%Y-%m-%d"
    ).date()

    if day < datetime(2022, 6, 1).date():
        continue

    ticker = TICKERS[stock_id]

    cutoff = datetime.combine(
        day, time(15, 30), tzinfo=NY
    ).astimezone(timezone.utc)

    start = cutoff - timedelta(days=LOOKBACK_DAYS)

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

    if day < datetime(2023, 1, 1).date():
        split = "train"
    elif day < datetime(2023, 4, 1).date():
        split = "val"
    else:
        split = "test"

    records.append({
        "market_index": i,
        "ticker": ticker,
        "input_end_date": str(day),
        "cutoff_utc": cutoff.isoformat(),
        "split": split,
        "has_news": bool(headlines),
        "headlines": headlines,
    })

    counts[split] += 1
    news_counts[split] += bool(headlines)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

with OUTPUT.open("w", encoding="utf-8") as f:
    json.dump(records, f, indent=2)

for split in ["train", "val", "test"]:
    print(
        f"{split}: {counts[split]} samples, "
        f"{news_counts[split]} with news"
    )

print("Total records:", len(records))
print("Saved:", OUTPUT)
