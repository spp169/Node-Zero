import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ["SCRATCH"]) / "node-zero"
RAW = ROOT / "data/raw/full_history"
BASE = ROOT / "data/processed/multimodal"
OUT = BASE / "clean_v1"
OUT.mkdir(parents=True, exist_ok=True)

WINDOW = 30

FEATURES = [
    "return_1", "return_2", "return_5",
    "open_close", "high_low", "overnight_gap",
    "volume_change", "log_volume",
    "sma_5", "sma_10", "sma_20",
    "volatility_5", "volatility_20",
    "rsi_14", "range_position", "momentum_10",
]

with (BASE / "alignment_timestamped_v2.json").open() as f:
    records = json.load(f)

def build_features(ticker):
    df = pd.read_csv(RAW / f"{ticker}.csv")
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").drop_duplicates("date")
    df = df.set_index("date")

    columns = ["open", "high", "low", "close", "volume"]
    df[columns] = df[columns].apply(pd.to_numeric, errors="coerce")
    df = df.dropna(subset=columns)
    df = df[(df["close"] > 0) & (df["volume"] > 0)].copy()

    price = df["close"]
    r = np.log(price / price.shift(1))

    f = pd.DataFrame(index=df.index)
    f["return_1"] = r
    f["return_2"] = np.log(price / price.shift(2))
    f["return_5"] = np.log(price / price.shift(5))
    f["open_close"] = np.log(price / df["open"])
    f["high_low"] = np.log(df["high"] / df["low"])
    f["overnight_gap"] = np.log(df["open"] / price.shift(1))
    f["volume_change"] = np.log(df["volume"] / df["volume"].shift(1))
    f["log_volume"] = np.log1p(df["volume"])

    for n in [5, 10, 20]:
        f[f"sma_{n}"] = price / price.rolling(n).mean() - 1

    for n in [5, 20]:
        f[f"volatility_{n}"] = r.rolling(n).std()

    delta = price.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    f["rsi_14"] = gain / (gain + loss).replace(0, np.nan)
    f["range_position"] = (
        (price - df["low"]) /
        (df["high"] - df["low"]).replace(0, np.nan)
    )
    f["momentum_10"] = price / price.shift(10) - 1

    next_return = price.shift(-1) / price - 1

    return f[FEATURES], next_return

prepared = {
    ticker: build_features(ticker)
    for ticker in ("AAPL", "MSFT")
}

samples = {"train": [], "val": [], "test": []}

for record in records:
    ticker = record["ticker"]
    day = pd.Timestamp(record["input_end_date"])
    split = record["split"]

    features, next_return = prepared[ticker]

    if day not in features.index:
        raise ValueError(f"Missing date: {ticker} {day}")

    # Locate the exact date, then take the 30 preceding trading rows.
    end = features.index.get_loc(day)

    if not isinstance(end, (int, np.integer)):
        raise ValueError(f"Nonunique date: {ticker} {day}")

    if end < WINDOW - 1:
        raise ValueError(f"Insufficient history: {ticker} {day}")

    window = features.iloc[end - WINDOW + 1:end + 1]
    x = window.to_numpy(dtype=np.float32)

    if not np.isfinite(x).all():
        raise ValueError(f"Invalid features: {ticker} {day}")

    ret = next_return.loc[day]

    if not np.isfinite(ret):
        raise ValueError(f"Invalid next-day label: {ticker} {day}")

    samples[split].append({
        "market": x,
        "label": int(ret > 0),
        "date": str(day.date()),
        "stock": 0 if ticker == "AAPL" else 1,
    })

output = {}

for split, rows in samples.items():
    output[split] = {
        "market": np.stack([r["market"] for r in rows]),
        "labels": np.asarray([r["label"] for r in rows], dtype=np.int64),
        "dates": np.asarray([r["date"] for r in rows], dtype="datetime64[D]"),
        "stocks": np.asarray([r["stock"] for r in rows], dtype=np.int64),
    }

# Fit statistics using ONLY the multimodal training samples.
train_x = output["train"]["market"].astype(np.float64)
mean = train_x.mean(axis=(0, 1))
std = train_x.std(axis=(0, 1))
std = np.maximum(std, 1e-6)

np.savez(OUT / "normalization.npz", mean=mean, std=std)

for split, payload in output.items():
    raw = payload["market"]
    payload["market"] = (
        (raw.astype(np.float64) - mean) / std
    ).astype(np.float32)

    assert np.isfinite(payload["market"]).all()

    path = OUT / f"market_{split}.npz"
    np.savez_compressed(path, **payload)

    print(
        split,
        "samples:", len(payload["labels"]),
        "market:", payload["market"].shape,
        "UP:", int(payload["labels"].sum()),
        "DOWN:", int((payload["labels"] == 0).sum()),
    )

print("Clean raw-price market rebuilding PASSED")
