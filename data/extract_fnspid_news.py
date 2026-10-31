import csv
import io
import os
import urllib.request
from pathlib import Path

URL = (
    "https://huggingface.co/datasets/Zihan1004/FNSPID/"
    "resolve/main/Stock_news/All_external.csv"
)

OUTPUT = (
    Path(os.environ["SCRATCH"])
    / "node-zero/data/raw/news/selected_headlines.csv"
)

TICKERS = {"AAPL", "MSFT", "AMZN", "GOOGL"}

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

request = urllib.request.Request(URL)

counts = {ticker: 0 for ticker in sorted(TICKERS)}

with urllib.request.urlopen(request, timeout=120) as response:
    stream = io.TextIOWrapper(
        response, encoding="utf-8-sig", newline=""
    )

    reader = csv.DictReader(stream)

    with OUTPUT.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=[
                "Date",
                "Article_title",
                "Stock_symbol",
                "Url",
                "Publisher",
            ],
        )
        writer.writeheader()

        for row in reader:
            ticker = (row.get("Stock_symbol") or "").strip().upper()
            headline = (row.get("Article_title") or "").strip()
            date = (row.get("Date") or "").strip()

            if ticker not in TICKERS or not headline or not date:
                continue

            writer.writerow({
                "Date": date,
                "Article_title": headline,
                "Stock_symbol": ticker,
                "Url": row.get("Url", ""),
                "Publisher": row.get("Publisher", ""),
            })
            counts[ticker] += 1

print("Filtered news counts:", counts)
print("Saved:", OUTPUT)
print("File size:", round(OUTPUT.stat().st_size / 1024**2, 2), "MB")
