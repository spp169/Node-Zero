import csv
import sys

csv.field_size_limit(sys.maxsize)
import io
import os
import time
from collections import Counter
from pathlib import Path
from urllib.request import Request, urlopen

URL = (
    "https://huggingface.co/datasets/Zihan1004/FNSPID/"
    "resolve/main/Stock_news/nasdaq_exteral_data.csv"
)

OUTPUT = (
    Path(os.environ["SCRATCH"])
    / "node-zero/data/raw/news/nasdaq_selected_headlines.csv"
)
TEMP = OUTPUT.with_suffix(".csv.part")

TICKERS = {"AAPL", "MSFT", "AMZN", "GOOGL"}

FIELDS = [
    "Date",
    "Article_title",
    "Stock_symbol",
    "Url",
    "Publisher",
]

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

counts = Counter()
processed = 0
start = time.monotonic()

request = Request(URL)

try:
    with urlopen(request, timeout=180) as response:
        stream = io.TextIOWrapper(
            response,
            encoding="utf-8-sig",
            errors="replace",
            newline="",
        )
        reader = csv.DictReader(stream)

        with TEMP.open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=FIELDS)
            writer.writeheader()

            for row in reader:
                processed += 1

                ticker = (row.get("Stock_symbol") or "").strip().upper()
                title = (row.get("Article_title") or "").strip()
                timestamp = (row.get("Date") or "").strip()

                if ticker in TICKERS and title and timestamp:
                    writer.writerow({
                        field: row.get(field, "")
                        for field in FIELDS
                    })
                    counts[ticker] += 1

                if processed % 100000 == 0:
                    output.flush()
                    print(
                        f"Processed {processed:,} articles | "
                        f"Matched {sum(counts.values()):,} | "
                        f"Elapsed {time.monotonic() - start:.0f}s",
                        flush=True,
                    )

    os.replace(TEMP, OUTPUT)

except Exception:
    print(
        f"Extraction interrupted. Partial output: {TEMP}",
        flush=True,
    )
    raise

print("Completed successfully!")
print("Ticker counts:", dict(counts))
print("Saved:", OUTPUT)
print("Size MB:", round(OUTPUT.stat().st_size / 1e6, 2))
