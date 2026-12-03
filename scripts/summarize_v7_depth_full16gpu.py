"""Summarize completed 16-GPU full-depth V7 runs with actual per-epoch logs.

Read only 2022 validation and training metrics. Never select a
checkpoint using 2023 held-out test data.
Usage:
    module load pytorch
    python scripts/summarize_v7_depth_full16gpu.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
JOBS = {
    (6, 42): 62316421,
    (6, 123): 62316441,
    (18, 42): 62316442,
    (18, 123): 62316443,
}


def read_completed_run(path: Path, layers: int, seed: int, job_id: int) -> tuple[dict, list[dict]]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if [int(r["epoch"]) for r in rows] != list(range(30)):
        raise ValueError(f"Expected 30 completed epochs in {path}")
    if any(int(r["world_size"]) != 16 for r in rows):
        raise ValueError(f"Unexpected GPU count in {path}")
    if any(int(r["max_steps"]) != 0 for r in rows):
        raise ValueError(f"Unexpected max-steps setting in {path}")

    steady = rows[2:]
    if any(not math.isfinite(float(r["date_examples_per_second"])) or
           float(r["date_examples_per_second"]) <= 0 for r in steady):
        raise ValueError(f"Invalid training throughput in {path}")
    if any(not math.isfinite(float(r["val_daily_spearman_ic"])) for r in rows):
        raise ValueError(f"Invalid 2022 validation IC in {path}")

    best = max(rows, key=lambda r: float(r["val_daily_spearman_ic"]))
    weights = sum(float(r["train_epoch_seconds"]) for r in steady)
    if weights <= 0:
        raise ValueError(f"Invalid total training time in {path}")
    examples = sum(int(r["train_date_examples"]) for r in steady)
    targets = sum(int(r["train_valid_stock_targets"]) for r in steady)
    summary = {
        "layers": layers,
        "seed": seed,
        "slurm_job_id": job_id,
        "gpus": 16,
        "epochs_completed": len(rows),
        "hidden": 768,
        "heads": 8,
        "batch_per_gpu": 1,
        "aggregate_date_examples_per_second": examples / weights,
        "aggregate_stock_targets_per_second": targets / weights,
        "peak_pytorch_allocated_gib": max(float(r["peak_gpu_memory_gb"]) for r in rows),
        "best_2022_val_spearman_ic": float(best["val_daily_spearman_ic"]),
        "best_epoch_zero_based": int(best["epoch"]),
        "metrics_file": str(path.relative_to(ROOT)),
    }
    trace = [
        {
            "layers": layers,
            "seed": seed,
            "slurm_job_id": job_id,
            "epoch": int(r["epoch"]),
            "throughput_dates_per_second": float(r["date_examples_per_second"]),
            "peak_pytorch_allocated_gib": float(r["peak_gpu_memory_gb"]),
            "val_spearman_ic": float(r["val_daily_spearman_ic"]),
        }
        for r in rows
    ]
    return summary, trace


def main() -> None:
    results = []
    traces = []
    for (depth, seed), job_id in JOBS.items():
        path = ROOT / f"runs/v7_depth_{depth}layers_seed{seed}_{job_id}/metrics.jsonl"
        if not path.is_file():
            print(f"NOT FOUND: {depth} layers seed {seed}: {path}")
            continue
        try:
            row, epoch_trace = read_completed_run(path, depth, seed, job_id)
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            print(f"SKIPPED INCOMPLETE: job {job_id}: {exc}")
            continue
        results.append(row)
        traces.extend(epoch_trace)

    if not results:
        print("No validated 16-GPU depth metrics available yet.")
        return

    summary = pd.DataFrame(results).sort_values(["layers", "seed"])
    out = ROOT / "results/v7_scaling/full16gpu_depth_summary.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out, index=False)
    pd.DataFrame(traces).to_csv(
        out.parent / "full16gpu_depth_epochs.csv", index=False
    )
    print(summary.round(5).to_string(index=False))
    print(f"Saved: {out}")
    print(f"Validated complete runs: {len(results)} of {len(JOBS)}.")
    print("These are exploratory 2022 validation metrics, not 2023 test forecasts.")


if __name__ == "__main__":
    main()
