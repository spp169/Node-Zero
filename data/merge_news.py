import csv
import os
from collections import Counter
from pathlib import Path

root = Path(os.environ["SCRATCH"]) / "node-zero/data/raw/news"

sources = [
    root / "selected_headlines.csv",
    root / "nasdaq_selected_headlines.csv",
]

output = root / "merged_headlines.csv"
temporary = root / "merged_headlines.csv.part"

fields = ["Date", "Article_title", "Stock_symbol", "Url", "Publisher"]

seen = set()
counts = Counter()
duplicates = Counter()

with temporary.open("w", newline="", encoding="utf-8") as dest:
    writer = csv.DictWriter(dest, fieldnames=fields)
    writer.writeheader()

    for source in sources:
        with source.open(newline="", encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                ticker = (row.get("Stock_symbol") or "").strip().upper()
                title = (row.get("Article_title") or "").strip()
                date = (row.get("Date") or "").strip()
                url = (row.get("Url") or "").strip()

                if not ticker or not title or not date:
                    continue

                if url:
                    key = (ticker, url.split("?")[0].rstrip("/").lower())
                else:
                    key = (ticker, date, " ".join(title.lower().split()))

                if key in seen:
                    duplicates[ticker] += 1
                    continue

                seen.add(key)

                writer.writerow({
                    "Date": date,
                    "Article_title": title,
                    "Stock_symbol": ticker,
                    "Url": url,
                    "Publisher": row.get("Publisher", ""),
                })
                counts[ticker] += 1

os.replace(temporary, output)

print("Unique articles by ticker:")
for ticker in ["AAPL", "MSFT", "AMZN", "GOOGL"]:
    print(
        f"{ticker}: {counts[ticker]:,} unique | "
        f"{duplicates[ticker]:,} duplicates"
    )

print("Total unique:", sum(counts.values()))
print("Total duplicates removed:", sum(duplicates.values()))
print("Saved:", output)
