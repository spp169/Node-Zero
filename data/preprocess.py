from pathlib import Path
import os

import numpy as np
import pandas as pd

ROOT = Path(os.environ["SCRATCH"]) / "node-zero"
RAW = ROOT / "data/raw/full_history"
OUT = ROOT / "data/processed"
OUT.mkdir(parents=True, exist_ok=True)

TICKERS = ["AAPL", "MSFT", "AMZN", "GOOGL"]
WINDOW = 30

FEATURES = [
    "return_1", "return_2", "return_5",
    "open_close", "high_low", "overnight_gap",
    "volume_change", "log_volume",
    "sma_5", "sma_10", "sma_20",
    "volatility_5", "volatility_20",
    "rsi_14", "range_position", "momentum_10",
]

def prepare_stock(ticker):
    df = pd.read_csv(RAW / f"{ticker}.csv")
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").drop_duplicates("date")
    df = df.set_index("date")

    numeric = ["open", "high", "low", "close", "adj close", "volume"]
    df[numeric] = df[numeric].apply(pd.to_numeric, errors="coerce")
    df = df.dropna(subset=numeric)
    df = df[(df["close"] > 0) & (df["adj close"] > 0)
            & (df["volume"] > 0)].copy()

    # Historical adjusted-price features
    factor = df["adj close"] / df["close"]
    aopen = df["open"] * factor
    ahigh = df["high"] * factor
    alow = df["low"] * factor
    price = df["adj close"]

    r = np.log(price / price.shift(1))

    f = pd.DataFrame(index=df.index)
    f["return_1"] = r
    f["return_2"] = np.log(price / price.shift(2))
    f["return_5"] = np.log(price / price.shift(5))
    f["open_close"] = np.log(price / aopen)
    f["high_low"] = np.log(ahigh / alow)
    f["overnight_gap"] = np.log(aopen / price.shift(1))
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
    f["range_position"] = (price - alow) / (ahigh - alow).replace(0, np.nan)
    f["momentum_10"] = price / price.shift(10) - 1

    # A row's features describe information through that day's close.
    # The label is the return on the NEXT trading day.
    next_return = price.shift(-1) / price - 1

    valid = (
        np.isfinite(f.to_numpy()).all(axis=1)
        & next_return.notna().to_numpy()
    )

    f = f.loc[valid]
    next_return = next_return.loc[valid]

    X, y, dates = [], [], []
    values = f[FEATURES].to_numpy(dtype=np.float32)

    for end in range(WINDOW - 1, len(f)):
        X.append(values[end - WINDOW + 1:end + 1])
        y.append(int(next_return.iloc[end] > 0))
        dates.append(f.index[end])

    return (
        np.asarray(X, dtype=np.float32),
        np.asarray(y, dtype=np.int64),
        np.asarray(dates, dtype="datetime64[D]"),
    )

all_x, all_y, all_dates, all_stocks = [], [], [], []

for stock_id, ticker in enumerate(TICKERS):
    x, y, dates = prepare_stock(ticker)
    print(f"{ticker}: {len(y)} prediction samples", flush=True)
    all_x.append(x)
    all_y.append(y)
    all_dates.append(dates)
    all_stocks.append(np.full(len(y), stock_id, dtype=np.int64))

X = np.concatenate(all_x)
y = np.concatenate(all_y)
dates = np.concatenate(all_dates)
stocks = np.concatenate(all_stocks)

# Chronological boundaries based on the available historical records.
train = dates < np.datetime64("2019-01-01")
val = (dates >= np.datetime64("2019-01-01")) & (
    dates < np.datetime64("2021-01-01"))
test = dates >= np.datetime64("2021-01-01")

assert train.sum() > 0 and val.sum() > 0 and test.sum() > 0

# Fit standardization parameters on the training set only.
mean = X[train].reshape(-1, len(FEATURES)).mean(axis=0)
std = X[train].reshape(-1, len(FEATURES)).std(axis=0)
std = np.maximum(std, 1e-6)
X = ((X - mean) / std).astype(np.float32)

for name, mask in [("train", train), ("val", val), ("test", test)]:
    np.savez_compressed(
        OUT / f"market_{name}.npz",
        X=X[mask], y=y[mask],
        dates=dates[mask], stocks=stocks[mask],
    )
    print(f"{name}: {mask.sum()} samples, shape={X[mask].shape}")

np.savez(OUT / "normalization.npz", mean=mean, std=std)
print("Saved processed datasets to:", OUT)
