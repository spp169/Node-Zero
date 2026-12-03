#!/usr/bin/env python3
"""Audit final V7 learning-rate runs from complete 2022 validation logs.

This reports validation-selected research metrics only. It never loads or
evaluates the frozen 2023 test set, never chooses a new trading strategy,
and never fabricates metrics for pending, failed, or incomplete jobs.

Run from the repository root on Perlmutter:
    module load pytorch
    python scripts/summarize_v7_final_20261201.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "v7_scaling"

# Exact Slurm IDs, rather than globbing arbitrary experiment directories.
# Original 30-epoch runs: 42 and 123. Additional 30-epoch seeds: 7, 17, 101.
# Long-training control: seed 42, 90 epochs per learning-rate variant.
JOBS = [
    ("equal", 42, 30, 62337307),
    ("separate", 42, 30, 62337305),
    ("equal", 123, 30, 62337319),
    ("separate", 123, 30, 62337308),
    ("equal", 7, 30, 62340567),
    ("separate", 7, 30, 62340568),
    ("equal", 17, 30, 62340569),
    ("separate", 17, 30, 62340570),
    ("equal", 101, 30, 62340571),
    ("separate", 101, 30, 62340573),
    ("equal", 42, 90, 62340574),
    ("separate", 42, 90, 62340575),
]
EXPECTED_NEWS_LR = {"equal": 0.0003, "separate": 0.0001}


def metrics_path(variant: str, seed: int, epochs: int, job_id: int) -> Path:
    suffix = f"seed{seed}"
    if (variant, seed, epochs, job_id) not in JOBS:
        raise ValueError("Unknown job specification")
    if job_id >= 62340567:
        suffix += f"_e{epochs}"
    return ROOT / "runs" / f"v7_lr_{variant}_{suffix}_{job_id}" / "metrics.jsonl"


def summarize(variant: str, seed: int, epochs: int, job_id: int) -> dict:
    path = metrics_path(variant, seed, epochs, job_id)
    rows = [json.loads(s) for s in path.read_text().splitlines() if s.strip()]
    if [int(r["epoch"]) for r in rows] != list(range(epochs)):
        raise ValueError(f"Expected exactly {epochs} sequential complete epochs")
    expected_news = EXPECTED_NEWS_LR[variant]
    for r in rows:
        if int(r["world_size"]) != 16 or int(r["max_steps"]) != 0:
            raise ValueError("Run does not use 16 GPUs and full epochs")
        if abs(float(r["price_lr"]) - 0.0003) > 1e-12:
            raise ValueError("Price LR mismatch")
        if abs(float(r["news_lr"]) - expected_news) > 1e-12:
            raise ValueError("News LR mismatch")
        if r["news_used"] is not True or r["relations_used"] is not False:
            raise ValueError("Unexpected model input configuration")
        for field in ("val_daily_spearman_ic", "train_epoch_seconds",
                      "train_date_examples", "peak_gpu_memory_gb"):
            if not math.isfinite(float(r[field])):
                raise ValueError(f"Non-finite {field}")
        if float(r["train_epoch_seconds"]) <= 0 or float(r["train_date_examples"]) <= 0:
            raise ValueError("Nonpositive training time or examples")
    best = max(rows, key=lambda r: float(r["val_daily_spearman_ic"]))
    first_30 = max(rows[:30], key=lambda r: float(r["val_daily_spearman_ic"]))
    steady = rows[2:]  # Exclude first two warmup epochs.
    seconds = sum(float(r["train_epoch_seconds"]) for r in steady)
    examples = sum(float(r["train_date_examples"]) for r in steady)
    result = {
        "slurm_job_id": job_id,
        "variant": variant,
        "seed": seed,
        "epochs_completed": epochs,
        "gpus": 16,
        "price_lr": 0.0003,
        "news_lr": expected_news,
        "best_2022_validation_spearman_ic": float(best["val_daily_spearman_ic"]),
        "best_epoch_zero_based": int(best["epoch"]),
        "best_first30_2022_validation_ic": float(first_30["val_daily_spearman_ic"]),
        "best_after30_2022_validation_ic": (
            max(float(r["val_daily_spearman_ic"]) for r in rows[30:])
            if epochs > 30 else float("nan")
        ),
        "steady_dates_per_second": examples / seconds,
        "peak_pytorch_allocated_gib": max(float(r["peak_gpu_memory_gb"]) for r in rows),
        "metrics_file": str(path.relative_to(ROOT)),
    }
    return result


def write_pairs(df: pd.DataFrame, epochs: int) -> None:
    selected = df.loc[df["epochs_completed"] == epochs]
    records = []
    for seed, group in selected.groupby("seed", sort=True):
        if set(group["variant"]) != {"equal", "separate"} or len(group) != 2:
            continue
        by_variant = group.set_index("variant")
        equal = float(by_variant.loc["equal", "best_2022_validation_spearman_ic"])
        separate = float(by_variant.loc["separate", "best_2022_validation_spearman_ic"])
        records.append({
            "seed": int(seed), "epochs": epochs,
            "equal_lr_ic": equal, "separate_lr_ic": separate,
            "separate_minus_equal_ic": separate - equal,
        })
    if not records:
        print(f"No complete matched {epochs}-epoch pairs yet.")
        return
    pairs = pd.DataFrame(records).sort_values("seed")
    path = OUT / f"final_lr_pairs_{epochs}epoch_20261201.csv"
    pairs.to_csv(path, index=False)
    print(f"Verified {len(pairs)} matched pairs at {epochs} epochs: {path}")
    print(pairs.round(6).to_string(index=False))
    if epochs == 30 and len(pairs) == 5:
        print("Five-seed mean paired 2022 validation IC difference:",
              round(float(pairs["separate_minus_equal_ic"].mean()), 6))
    if epochs == 30 and len(pairs) < 5:
        print("Five-seed conclusion withheld until all five paired seeds complete.")


def main() -> None:
    valid = []
    for variant, seed, epochs, job_id in JOBS:
        path = metrics_path(variant, seed, epochs, job_id)
        if not path.is_file():
            print(f"NOT READY: {job_id} ({variant}, seed={seed}, epochs={epochs})")
            continue
        try:
            valid.append(summarize(variant, seed, epochs, job_id))
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            print(f"INCOMPLETE/INVALID: job {job_id}: {exc}")
    print(f"Validated {len(valid)} of {len(JOBS)} runs by their complete training metrics.")
    if not valid:
        return
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(valid).sort_values(["epochs_completed", "seed", "variant"])
    path = OUT / "final_lr_all_verified_20261201.csv"
    df.to_csv(path, index=False)
    print(f"Saved: {path}")
    write_pairs(df, 30)
    write_pairs(df, 90)
    print("These values are 2022 validation-selected research metrics, not 2023 results.")
    print("Confirm Slurm COMPLETED with ExitCode 0:0 before citing a run.")


if __name__ == "__main__":
    main()
