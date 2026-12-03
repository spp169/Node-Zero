"""Summarize completed 4-GPU V7 depth benchmark runs from actual metrics.

Usage: python scripts/summarize_v7_depth_regular4gpu.py
The summaries are exploratory 2022 validation diagnostics, not 2023 test results.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
LAYERS = (6, 12, 18)


def summarize_run(path: Path, layers: int) -> dict:
    records = [
        json.loads(line) for line in path.read_text().splitlines()
        if line.strip()
    ]
    expected_epochs = 12
    epochs = [r["epoch"] for r in records]
    if epochs != list(range(expected_epochs)):
        raise ValueError(
            f"Incomplete or inconsistent epochs in {path}: {epochs}"
        )
    if any(int(r["world_size"]) != 4 for r in records):
        raise ValueError(f"Expected 4 GPU ranks in {path}")

    measured = records[2:]  # Exclude first two warmup epochs.
    throughput = [
        float(r["date_examples_per_second"]) for r in measured
    ]
    if not all(math.isfinite(x) and x > 0 for x in throughput):
        raise ValueError(f"Bad throughput in {path}")
    validation = [
        (float(r["val_daily_spearman_ic"]), r["epoch"])
        for r in records
    ]
    validation = [(score, epoch) for score, epoch in validation
                  if math.isfinite(score)]
    if not validation:
        raise ValueError(f"Missing validation IC in {path}")
    best_ic, best_epoch = max(validation)

    return {
        "layers": layers,
        "gpus": 4,
        "seed": 42,
        "epochs_completed": len(records),
        "max_steps_per_epoch": 80,
        "per_gpu_batch": 1,
        "mean_dates_per_second_after_warmup": sum(throughput) / len(throughput),
        "peak_pytorch_allocated_gib": max(float(r["peak_gpu_memory_gb"]) for r in records),
        "best_2022_validation_spearman_ic": best_ic,
        "best_epoch_zero_based": best_epoch,
        "metric_file": str(path.relative_to(ROOT)),
    }


def main() -> None:
    rows = []
    for depth in LAYERS:
        paths = sorted(ROOT.glob(
            f"runs/v7_depth_regular4gpu_{depth}layers_seed42_*/metrics.jsonl"
        ))
        if not paths:
            print(f"NOT YET COMPLETE: {depth} layers (no metric files found)")
            continue
        for path in paths:
            try:
                rows.append(summarize_run(path, depth))
            except (ValueError, KeyError, json.JSONDecodeError) as exc:
                print(f"SKIP INCOMPLETE: {path}: {exc}")

    if not rows:
        print("No completed depth runs to summarize.")
        return

    df = pd.DataFrame(rows).sort_values(["layers", "metric_file"])
    print("\nV7 depth results — controlled 4-GPU 12-epoch experiment")
    print(df.to_string(index=False))
    out = ROOT / "results/v7_scaling/regular4gpu_depth_summary.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Saved: {out}")
    print("Exploratory 2022 validation only; not a matched full 16-GPU test.")


if __name__ == "__main__":
    main()
