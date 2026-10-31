import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(os.environ["SCRATCH"]) / "node-zero"
BASE = ROOT / "data/processed/multimodal"
SOURCE = BASE / "clean_v1"
OUT = BASE / "exp011"
OUT.mkdir(parents=True, exist_ok=True)

# Load all samples without modifying existing files.
parts = []

for split in ("train", "val", "test"):
    with np.load(
        SOURCE / f"multimodal_{split}_normalized.npz",
        allow_pickle=False,
    ) as data:
        parts.append({
            key: data[key].copy()
            for key in data.files
        })

fields = ("market", "news", "news_mask",
          "labels", "dates", "stocks")

all_data = {
    key: np.concatenate([part[key] for part in parts], axis=0)
    for key in fields
}

dates = all_data["dates"]

train = (
    (dates >= np.datetime64("2022-06-01")) &
    (dates < np.datetime64("2023-07-01"))
)

val = (
    (dates >= np.datetime64("2023-07-01")) &
    (dates < np.datetime64("2023-10-01"))
)

test = (
    (dates >= np.datetime64("2023-10-01")) &
    (dates < np.datetime64("2024-01-01"))
)

assert int(train.sum()) == 544
assert int(val.sum()) == 126
assert int(test.sum()) == 122
assert np.all(train.astype(int) + val.astype(int)
              + test.astype(int) == 1)

# Undo the clean_v1 training normalization.
with np.load(SOURCE / "normalization.npz") as data:
    old_mean = data["mean"]
    old_std = data["std"]

raw_market = (
    all_data["market"].astype(np.float64) * old_std
    + old_mean
)

# Refit normalization on Experiment 011 training samples only.
mean = raw_market[train].mean(axis=(0, 1))
std = raw_market[train].std(axis=(0, 1))
std = np.maximum(std, 1e-6)

np.savez(
    OUT / "normalization.npz",
    mean=mean,
    std=std,
)

normalized = ((raw_market - mean) / std).astype(np.float32)
assert np.isfinite(normalized).all()

for name, mask in [
    ("train", train),
    ("val", val),
    ("test", test),
]:
    payload = {
        key: values[mask]
        for key, values in all_data.items()
    }
    payload["market"] = normalized[mask]

    path = OUT / f"multimodal_{name}_normalized.npz"
    np.savez_compressed(path, **payload)

    print(f"\n{name.upper()}")
    print("Samples:", len(payload["labels"]))
    print("Market:", payload["market"].shape)
    print("News:", payload["news"].shape)
    print("With news:",
          int(payload["news_mask"].any(axis=1).sum()))
    print("UP:", int(payload["labels"].sum()))
    print("DOWN:", int((payload["labels"] == 0).sum()))
    print("First date:", payload["dates"].min())
    print("Last date:", payload["dates"].max())

print("\nExperiment 011 dataset construction PASSED")
