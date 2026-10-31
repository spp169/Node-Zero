import csv
import os
from collections import Counter
from datetime import datetime
from pathlib import Path

path = (
    Path(os.environ["SCRATCH"])
    / "node-zero/data/raw/news/merged_headlines.csv"
)

tickers = ["AAPL", "MSFT", "AMZN", "GOOGL"]
counts = Counter()
invalid = 0

with path.open(newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        ticker = row["Stock_symbol"].strip().upper()
        raw_date = row["Date"].strip()

        if ticker not in tickers:
            continue

        try:
            dt = datetime.strptime(
                raw_date, "%Y-%m-%d %H:%M:%S UTC"
            )
        except ValueError:
            invalid += 1
            continue

        counts[(ticker, dt.year)] += 1

years = sorted({year for _, year in counts})

print("\nNEWS COVERAGE BY YEAR")
print(f"{'Year':<8}" + "".join(f"{t:>10}" for t in tickers))

for year in years:
    print(
        f"{year:<8}"
        + "".join(f"{counts[(t, year)]:>10,}" for t in tickers)
    )

print("\nTOTALS")
for ticker in tickers:
    total = sum(counts[(ticker, year)] for year in years)
    print(f"{ticker}: {total:,}")

print("Invalid timestamps:", invalid)
