"""Summarize a matched four-job 16-GPU V7 price/news LR experiment.

Measured values come only from each run's full 30 epoch JSONL log.
This script DOES NOT load or evaluate the frozen 2023 test.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
CONFIG = {"separate": 0.0001, "equal": 0.0003}
SEEDS = (42, 123)


def summarize_run(path: Path, variant: str, seed: int) -> dict:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if [int(r["epoch"]) for r in rows] != list(range(30)):
        raise ValueError("Expected 30 complete numbered epochs")
    for r in rows:
        if int(r["world_size"]) != 16 or int(r["max_steps"]) != 0:
            raise ValueError("Not a complete full-epoch 16-GPU experiment")
        if abs(float(r["price_lr"]) - 0.0003) > 1e-12:
            raise ValueError("Price learning rate differs")
        if abs(float(r["news_lr"]) - CONFIG[variant]) > 1e-12:
            raise ValueError("News learning rate differs")
        if not bool(r["news_used"]):
            raise ValueError("News branch must be enabled")
    selected = max(rows, key=lambda r: float(r["val_daily_spearman_ic"]))
    warm = rows[2:]
    seconds = sum(float(r["train_epoch_seconds"]) for r in warm)
    examples = sum(float(r["train_date_examples"]) for r in warm)
    ic = float(selected["val_daily_spearman_ic"])
    if not seconds > 0 or not examples > 0 or not math.isfinite(ic):
        raise ValueError("Invalid timing or 2022 validation metrics")
    return {
        "variant": variant,
        "seed": seed,
        "gpus": 16,
        "epochs_completed": 30,
        "price_lr": 0.0003,
        "news_lr": CONFIG[variant],
        "best_2022_validation_spearman_ic": ic,
        "best_epoch_zero_based": int(selected["epoch"]),
        "steady_dates_per_second": examples / seconds,
        "peak_pytorch_allocated_gib": max(float(r["peak_gpu_memory_gb"]) for r in rows),
        "metrics_file": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
    }


def main():
    results = []
    for variant in CONFIG:
        for seed in SEEDS:
            files = sorted(ROOT.glob(
                f"runs/v7_lr_{variant}_seed{seed}_*/metrics.jsonl"
            ))
            if not files:
                print(f"MISSING: variant={variant} seed={seed}")
                continue
            for path in files:
                try:
                    results.append(summarize_run(path, variant, seed))
                except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
                    print(f"SKIP INCOMPLETE: {path}: {exc}")
    if not results:
        print("No complete learning-rate experiments yet.")
        return

    out = ROOT / "results/v7_scaling"
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(results).sort_values(["seed", "variant", "metrics_file"])
    df.to_csv(out / "news_learning_rate_16gpu.csv", index=False)
    print(df.round(6).to_string(index=False))

    if set(zip(df["variant"], df["seed"])) == {
        (variant, seed) for variant in CONFIG for seed in SEEDS
    } and not df.duplicated(["variant", "seed"]).any():
        pivot = df.pivot(
            index="seed", columns="variant",
            values="best_2022_validation_spearman_ic"
        )
        paired = pd.DataFrame({
            "seed": pivot.index,
            "equal_lr_ic": pivot["equal"].values,
            "separate_lr_ic": pivot["separate"].values,
        })
        paired["separate_minus_equal_ic"] = (
            paired["separate_lr_ic"] - paired["equal_lr_ic"]
        )
        paired.to_csv(
            out / "news_learning_rate_16gpu_paired.csv", index=False
        )
        print("\nPaired 2022 validation IC comparison:\n",
              paired.round(6).to_string(index=False))
    else:
        print("Paired comparisons withheld until all four distinct "
              "16-GPU runs complete with validated metrics.")
    print("This is a 2022 validation ablation, NOT a new 2023 trading result.")


if __name__ == "__main__":
    main()
