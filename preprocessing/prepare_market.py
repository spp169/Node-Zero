"""Prepare an AAPL development dataset. No financial results yet."""
import csv
from pathlib import Path

import numpy as np


SOURCE = Path("data/raw/fnspid/prices/AAPL.csv")
OUTPUT = Path("data/processed/aapl_development.npz")
WINDOW = 30

# Provisional development splits, based on target dates.
VALIDATION_START = "2018-01-01"
TEST_START = "2021-01-01"

FEATURE_NAMES = [
    "adjusted_log_return",
    "close_vs_open",
    "high_vs_low",
    "close_vs_low",
    "log_volume",
]


def main():
    with SOURCE.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))

    rows.sort(key=lambda row: row["date"])
    dates = np.array([row["date"] for row in rows])

    if len(set(dates)) != len(dates):
        raise ValueError("Duplicate dates found.")

    columns = ["open", "high", "low", "close", "adj close", "volume"]
    values = np.array(
        [[float(row[column]) for column in columns] for row in rows],
        dtype=np.float64,
    )

    if not np.isfinite(values).all():
        raise ValueError("Missing or nonfinite numbers found.")
    if (values[:, :5] <= 0).any() or (values[:, 5] < 0).any():
        raise ValueError("Nonpositive prices or negative volume found.")

    opening, high, low, close, adjusted, volume = values.T

    # Each feature uses only its own day or an earlier day.
    features = np.column_stack([
        np.log(adjusted[1:] / adjusted[:-1]),
        close[1:] / opening[1:] - 1,
        high[1:] / low[1:] - 1,
        close[1:] / low[1:] - 1,
        np.log1p(volume[1:]),
    ])
    feature_dates = dates[1:]

    # End indexes refer to feature rows. Leave a following day for targets.
    ends = np.arange(WINDOW - 1, len(features) - 1)
    input_end_dates = feature_dates[ends]
    target_dates = feature_dates[ends + 1]

    returns = adjusted[ends + 2] / adjusted[ends + 1] - 1
    labels = np.ones(len(returns), dtype=np.int64)
    labels[returns < -0.005] = 0
    labels[returns > 0.0055] = 2

    masks = {
        "train": target_dates < VALIDATION_START,
        "validation": (
            (target_dates >= VALIDATION_START)
            & (target_dates < TEST_START)
        ),
        "test": target_dates >= TEST_START,
    }
    if not all(mask.any() for mask in masks.values()):
        raise ValueError("A split is empty. Check the date boundaries.")

    # Fit normalization on unique feature rows used by training windows.
    last_train_end = ends[masks["train"]][-1]
    training_features = features[:last_train_end + 1]
    mean = training_features.mean(axis=0)
    scale = training_features.std(axis=0)
    scale[scale < 1e-8] = 1.0
    normalized = (features - mean) / scale

    windows = np.stack([
        normalized[end - WINDOW + 1:end + 1]
        for end in ends
    ]).astype(np.float32)

    if not np.isfinite(windows).all():
        raise ValueError("Nonfinite normalized features found.")
    if not (input_end_dates < target_dates).all():
        raise ValueError("Input dates must precede target dates.")

    payload = {
        "feature_names": np.array(FEATURE_NAMES),
        "mean": mean,
        "scale": scale,
        "ticker": np.array("AAPL"),
    }

    for name, mask in masks.items():
        payload[f"{name}_x"] = windows[mask]
        payload[f"{name}_y"] = labels[mask]
        payload[f"{name}_return"] = returns[mask]
        payload[f"{name}_input_end"] = input_end_dates[mask]
        payload[f"{name}_target_date"] = target_dates[mask]

        counts = np.bincount(labels[mask], minlength=3)
        print(
            f"{name}: shape={windows[mask].shape}, "
            f"targets={target_dates[mask][0]} to {target_dates[mask][-1]}, "
            f"DOWN/FLAT/UP={counts.tolist()}"
        )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUTPUT, **payload)
    print("Saved:", OUTPUT)
    print("Development data only. No model has been trained on it yet.")


if __name__ == "__main__":
    main()