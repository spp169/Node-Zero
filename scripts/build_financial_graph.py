"""Build a source-documented financial relationship graph for V7."""

import argparse
import csv
import json
from datetime import date
from pathlib import Path

import numpy as np

CHANNELS = {
    "competitor": 0,
    "supplier": 1,
    "industry": 2,
}

REQUIRED = {
    "source",
    "target",
    "relationship",
    "weight",
    "effective_date",
    "known_date",
    "source_url",
}


def build_graph(manifest, relationships, as_of):
    """Return [stocks, stocks, 3] graph, using only known relationships."""

    tickers = manifest["tickers"]
    if len(tickers) != len(set(tickers)):
        raise ValueError("Duplicate tickers in manifest")

    index = {ticker: i for i, ticker in enumerate(tickers)}
    graph = np.zeros((len(tickers), len(tickers), 3), dtype=np.float32)

    cutoff = date.fromisoformat(as_of)
    accepted = 0
    skipped_future = 0
    skipped_outside_universe = 0
    seen = set()

    for row in relationships:
        missing = REQUIRED - set(row)
        if missing:
            raise ValueError(f"Missing columns: {sorted(missing)}")

        source = row["source"].strip()
        target = row["target"].strip()
        kind = row["relationship"].strip().lower()

        if kind not in CHANNELS:
            raise ValueError(f"Unknown relationship: {kind}")

        if not row["source_url"].strip():
            raise ValueError(f"Missing evidence URL: {source} -> {target}")

        effective = date.fromisoformat(row["effective_date"])
        known = date.fromisoformat(row["known_date"])

        if effective > cutoff or known > cutoff:
            skipped_future += 1
            continue

        if source not in index or target not in index:
            skipped_outside_universe += 1
            continue

        if source == target:
            raise ValueError(f"Self-relationship: {source}")

        weight = float(row["weight"])

        if not np.isfinite(weight) or not 0 < weight <= 1:
            raise ValueError(f"Invalid weight: {weight}")

        channel = CHANNELS[kind]
        key = (source, target, channel)

        if key in seen:
            raise ValueError(f"Duplicate relationship: {key}")

        seen.add(key)

        i, j = index[source], index[target]

        # adj[receiver, sender] controls information aggregation.
        # Supplier CSV rows describe supplier -> customer influence.
        if kind == "supplier":
            graph[j, i, channel] = weight
        else:
            graph[i, j, channel] = weight
            graph[j, i, channel] = weight
            seen.add((target, source, channel))

        accepted += 1

    return graph, {
        "as_of": as_of,
        "tickers": len(tickers),
        "accepted_relationships": accepted,
        "skipped_future": skipped_future,
        "skipped_outside_universe": skipped_outside_universe,
        "nonzero_edges_by_channel": {
            kind: int(np.count_nonzero(graph[:, :, channel]))
            for kind, channel in CHANNELS.items()
        },
        "ticker_order": tickers,
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--manifest", required=True)
    parser.add_argument("--relationships", required=True)
    parser.add_argument("--as-of", required=True)
    parser.add_argument("--output", required=True)

    args = parser.parse_args()

    manifest = json.loads(Path(args.manifest).read_text())

    with open(args.relationships, newline="") as f:
        reader = csv.DictReader(f)
        relationships = list(reader)

    graph, report = build_graph(
        manifest,
        relationships,
        args.as_of,
    )

    output = Path(args.output)

    if output.suffix != ".npy":
        raise ValueError("Output must have a .npy extension")

    report_path = output.with_suffix(".json")

    for target in (output, report_path):
        if target.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing output: {target}"
            )

    output.parent.mkdir(parents=True, exist_ok=True)

    np.save(output, graph)
    report_path.write_text(json.dumps(report, indent=2))

    print("=== FINANCIAL GRAPH BUILT ===")
    print("Shape:", graph.shape)
    print(json.dumps({
        k: v for k, v in report.items()
        if k != "ticker_order"
    }, indent=2))


if __name__ == "__main__":
    main()
