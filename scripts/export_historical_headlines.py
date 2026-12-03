"""Export point-in-time-conservative, headline-only evidence for the portable demo.

Input remains private on Perlmutter; the output has no full article texts.
Usage:
  python scripts/export_historical_headlines.py
"""
from __future__ import annotations

import argparse
import json
from datetime import date, datetime, time, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/processed/v6_multimodal/merged_news_125stocks.csv"
DEST = ROOT / "demo_data/research_documents.jsonl"
NY = ZoneInfo("America/New_York")


def headline_record(raw: dict, start: date, end: date) -> dict | None:
    """Return a source-linked headline, conservatively available the next day."""
    stamp = str(raw.get("Date", ""))[:10]
    try:
        observed = date.fromisoformat(stamp)
    except ValueError:
        return None
    if not start <= observed <= end:
        return None
    ticker = str(raw.get("Stock_symbol", "")).strip().upper()
    title = str(raw.get("Article_title", "")).strip()
    url = str(raw.get("Url", "")).strip()
    if not ticker or not title or not url.startswith("https://"):
        return None

    # Most CSV times are 00:00 UTC and may encode only calendar day.
    # Never claim those are actual publication times. Conservatively
    # make each item available AFTER the end of its source-reported day.
    available = datetime.combine(observed, time.max, tzinfo=NY)
    return {
        "tickers": [ticker],
        "title": title,
        "text": "HEADLINE ONLY (no article body): " + title,
        "source_url": url,
        "source_reported_date": stamp,
        "publisher": str(raw.get("Publisher", "")),
        "evidence_type": "headline_only",
        "date_quality": "source-reported day, time not independently verified",
        "available_at_utc": available.astimezone(timezone.utc).isoformat(),
    }


def export(source: Path, dest: Path, start: date, end: date) -> int:
    if start > end:
        raise ValueError("Start date is after end date")
    if not source.is_file():
        raise FileNotFoundError(source)
    dest.parent.mkdir(parents=True, exist_ok=True)
    required = ["Date", "Article_title", "Stock_symbol", "Url", "Publisher", "article_key"]
    seen: set[tuple[str, str]] = set()
    n = 0
    with dest.open("w", encoding="utf-8") as f:
        for chunk in pd.read_csv(
            source, usecols=required, chunksize=50000,
            dtype=str, keep_default_na=False,
        ):
            for raw in chunk.to_dict("records"):
                record = headline_record(raw, start, end)
                if record is None:
                    continue
                identity = (str(raw["article_key"]), record["tickers"][0])
                if identity in seen:
                    continue
                seen.add(identity)
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                n += 1
    return n


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=DEST)
    parser.add_argument("--start", type=date.fromisoformat, default=date(2022, 12, 1))
    parser.add_argument("--end", type=date.fromisoformat, default=date(2023, 12, 21))
    args = parser.parse_args()
    n = export(args.source, args.output, args.start, args.end)
    print(f"Exported {n:,} source-linked headline records to {args.output}")
    print(f"File size: {args.output.stat().st_size / (1024 * 1024):.2f} MiB")
    print("Important: Source-reported dates are not independent timestamp audits.")
    print("Only headlines and source links are exported, never article bodies.")


if __name__ == "__main__":
    main()
