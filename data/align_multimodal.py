import csv
import os
from collections import defaultdict
from datetime import datetime, timedelta, time, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

ROOT = Path(os.environ["SCRATCH"]) / "node-zero"
NEWS = ROOT / "data/raw/news/merged_headlines.csv"
MARKET = ROOT / "data/processed/market_test.npz"
OUTPUT = ROOT / "data/processed/multimodal"

OUTPUT.mkdir(parents=True, exist_ok=True)

TICKERS = {0: "AAPL", 1: "MSFT"}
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

        if title:
            news[ticker].append((published, title))

for ticker in news:
    news[ticker].sort(key=lambda item: item[0])

with np.load(MARKET) as data:
    X = data["X"]
    y = data["y"]
    dates = data["dates"]
    stocks = data["stocks"]

records = []

for i in range(len(y)):
    stock_id = int(stocks[i])

    if stock_id not in TICKERS:
        continue

    ticker = TICKERS[stock_id]
    day = datetime.strptime(
        str(dates[i]), "%Y-%m-%d"
    ).date()

    cutoff = datetime.combine(
        day, time(16, 0), tzinfo=NY
    ).astimezone(timezone.utc)

    start = cutoff - timedelta(days=7)

    headlines = [
        title
        for published, title in news[ticker]
        if start <= published <= cutoff
    ]

    if day < datetime(2022, 6, 1).date():
        continue

    if day < datetime(2023, 1, 1).date():
        split = "train"
    elif day < datetime(2023, 4, 1).date():
        split = "val"
    else:
        split = "test"

    records.append({
        "index": i,
        "ticker": ticker,
        "date": str(day),
        "split": split,
        "headlines": headlines,
        "has_news": int(bool(headlines)),
    })

counts = defaultdict(int)
with_news = defaultdict(int)

for record in records:
    counts[record["split"]] += 1
    with_news[record["split"]] += record["has_news"]

for split in ["train", "val", "test"]:
    print(
        f"{split}: {counts[split]} market samples, "
        f"{with_news[split]} with news"
    )

import json

out = OUTPUT / "alignment.json"

with out.open("w", encoding="utf-8") as f:
    json.dump(records, f)

print("Saved:", out)
