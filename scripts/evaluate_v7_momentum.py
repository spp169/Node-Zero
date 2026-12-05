"""CPU-only 2022 momentum baseline using the V6 price dataset.

Reproduces the December 5, 2026 terminal calculation. Does not evaluate test dates.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def ranks(x):
    order = np.argsort(x, kind="stable")
    result = np.empty(len(x), dtype=np.float64)
    result[order] = np.arange(len(x))
    return result


def evaluate(root):
    meta = json.loads((root / "manifest.json").read_text())
    close = np.load(root / "reference_close.npy", mmap_mode="r")
    eligible = np.load(root / "eligible.npy", mmap_mode="r")
    target = np.load(root / "returns_1d.npy", mmap_mode="r")
    indices = np.load(root / "val_indices.npy")
    dates = np.load(root / "dates.npy", allow_pickle=False)
    if len(indices) != 246 or not all(str(dates[i]).startswith("2022") for i in indices):
        raise ValueError("Expected 246 validation dates in 2022")
    print("Stocks:", len(meta["tickers"]))
    print("Validation dates:", len(indices))
    print("First date:", dates[indices[0]])
    print("Last date:", dates[indices[-1]])
    for horizon in (5, 20, 60):
        scores, stock_counts = [], []
        for i in indices:
            i = int(i)
            if i < horizon:
                continue
            current, previous, y = close[i], close[i-horizon], target[i]
            mask = (eligible[i].astype(bool) & eligible[i-horizon].astype(bool)
                    & np.isfinite(current) & np.isfinite(previous) & np.isfinite(y)
                    & (current > 0) & (previous > 0))
            if mask.sum() < 20:
                continue
            x = np.log(current[mask] / previous[mask])
            actual = y[mask]
            if x.std() < 1e-10 or actual.std() < 1e-10:
                continue
            scores.append(float(np.corrcoef(ranks(x), ranks(actual))[0, 1]))
            stock_counts.append(int(mask.sum()))
        print(f"{horizon:2d}-day momentum: IC={np.mean(scores):+.6f}, "
              f"dates={len(scores)}, avg stocks={np.mean(stock_counts):.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    evaluate(parser.parse_args().data)
