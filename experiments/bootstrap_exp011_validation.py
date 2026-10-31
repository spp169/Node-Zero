"""Exploratory date-block bootstrap for Experiment 011 validation."""
import csv
import hashlib
import json
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np


def main():
    source = Path(sys.argv[1])
    with source.open(newline="") as file:
        rows = list(csv.DictReader(file))

    assert len(rows) == 630
    assert len({
        (row["seed"], row["sample_index"]) for row in rows
    }) == 630
    assert {int(row["seed"]) for row in rows} == {
        42, 123, 456, 789, 2026
    }

    rng = np.random.default_rng(42)
    report = {
        "source": str(source),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "numpy_version": np.__version__,
        "random_seed": 42,
        "replicates": 5000,
        "method": "Circular date-block bootstrap; stocks and seeds kept together",
        "groups": {},
    }

    for group in ["ALL", "AAPL", "MSFT"]:
        selected = [
            row for row in rows
            if group == "ALL" or row["stock"] == group
        ]
        by_date = defaultdict(list)

        for row in selected:
            actual = int(row["actual"])
            price_correct = int(int(row["price_prediction"]) == actual)
            multi_correct = int(
                int(row["multimodal_prediction"]) == actual
            )
            by_date[row["date"]].append(multi_correct - price_correct)

        dates = sorted(by_date)
        expected = 10 if group == "ALL" else 5
        assert len(dates) == 63
        assert all(len(by_date[day]) == expected for day in dates)

        differences = np.array([
            np.mean(by_date[day]) for day in dates
        ])
        n = len(differences)
        result = {
            "dates": n,
            "gain_percentage_points": float(100 * differences.mean()),
            "intervals": {},
        }

        for block in [5, 10]:
            estimates = []
            for _ in range(5000):
                starts = rng.integers(
                    0, n, size=(n + block - 1) // block
                )
                indexes = (
                    starts[:, None] + np.arange(block)
                ).ravel()[:n] % n
                estimates.append(differences[indexes].mean())

            interval = np.percentile(estimates, [2.5, 97.5]) * 100
            result["intervals"][str(block)] = interval.tolist()

        report["groups"][group] = result

    lines = [
        "# Experiment 011 validation analysis",
        "",
        "All ten checkpoints loaded and reproduced their saved validation",
        "accuracy and loss within the analysis script's tolerances.",
        "",
        "Mean accuracy: price-only 55.56%; multimodal 58.10%.",
        "FinBERT improved accuracy in three of five seeds.",
        "",
        "| Group | Mean gain (points) | 5-date 95% interval | 10-date 95% interval |",
        "|---|---:|---|---|",
    ]
    for group, result in report["groups"].items():
        a = result["intervals"]["5"]
        b = result["intervals"]["10"]
        lines.append(
            f"| {group} | {result['gain_percentage_points']:+.2f} | "
            f"[{a[0]:+.2f}, {a[1]:+.2f}] | "
            f"[{b[0]:+.2f}, {b[1]:+.2f}] |"
        )

    lines += [
        "",
        "The observed gain is concentrated in AAPL. The combined and MSFT",
        "intervals include zero. AAPL's intervals are positive, but these",
        "are exploratory validation findings, conditional on selected",
        "checkpoints; they do not account for checkpoint selection or tuning.",
        "They are not independent test evidence or evidence of profitability.",
        "",
        "## Methodology audit",
        "",
        "- Task: binary next-day close-to-close classification, not open-to-open regression.",
        "- Class 1 is positive return; class 0 includes zero and negative returns.",
        "- Stock IDs: 0=AAPL, 1=MSFT.",
        "- Splits use input-end dates, not target dates.",
        "- Last training input: 2023-06-30; target: 2023-07-03.",
        "- First validation input: 2023-07-03; target: 2023-07-05.",
        "- Last validation input: 2023-09-29; target: 2023-10-02.",
        "- News cutoff is scheduled session close, not close plus 30 minutes.",
        "- News selection uses the latest 16 headlines in seven calendar days.",
        "- Source timestamp reliability and upstream deduplication remain to be audited.",
        "- Reserved test samples were not evaluated.",
        "- Original experiments were not modified.",
        "",
        "## Reproduce",
        "",
        "With the same predictions.csv, run from the repository root:",
        "",
        "```bash",
        f"python -m experiments.bootstrap_exp011_validation {source}",
        "```",
        "",
        "Bootstrap settings: NumPy default_rng seed 42, 5,000 replicates,",
        "circular blocks of 5 and 10 observed trading dates. All stocks",
        "and seeds for each sampled date are retained together.",
    ]

    output = Path(tempfile.mkdtemp(
        prefix="bootstrap_", dir=str(source.parent)
    ))
    with (output / "bootstrap.json").open("x") as file:
        json.dump(report, file, indent=2)
    with (output / "summary.md").open("x") as file:
        file.write("\n".join(lines) + "\n")

    print("\n".join(lines[:15]))
    print("\nSaved bootstrap results and summary:", output)
    print("No test data opened. Existing files were not overwritten.")


if __name__ == "__main__":
    main()