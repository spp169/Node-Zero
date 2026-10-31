import json
import os
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(os.environ["SCRATCH"]) / "node-zero"
DIR = ROOT / "data/processed/multimodal"
MARKET = ROOT / "data/processed/market_test.npz"

with (DIR / "alignment_timestamped.json").open() as f:
    records = json.load(f)

with (DIR / "finbert_article_keys.json").open() as f:
    keys = json.load(f)

with np.load(DIR / "finbert_embeddings.npz") as data:
    embeddings = data["embeddings"]

with np.load(MARKET, allow_pickle=False) as data:
    market_x = data["X"]
    market_y = data["y"]
    market_dates = data["dates"]
    market_stocks = data["stocks"]

assert embeddings.shape == (len(keys), 768)
assert np.isfinite(embeddings).all()

lookup = {key: i for i, key in enumerate(keys)}
assert len(lookup) == len(keys)

ticker_ids = {"AAPL": 0, "MSFT": 1}
buffers = {
    split: {"market": [], "news": [], "mask": [],
            "labels": [], "dates": [], "stocks": []}
    for split in ("train", "val", "test")
}

for record in records:
    split = record["split"]
    assert split in buffers

    idx = int(record["market_index"])
    ticker = record["ticker"]
    day = record["input_end_date"]

    assert int(market_stocks[idx]) == ticker_ids[ticker]
    assert str(market_dates[idx]) == day

    cutoff = datetime.fromisoformat(record["cutoff_utc"])
    assert len(record["headlines"]) <= 16

    news = np.zeros((16, 768), dtype=np.float32)
    mask = np.zeros(16, dtype=np.bool_)

    for j, article in enumerate(record["headlines"]):
        published = datetime.fromisoformat(article["published_utc"])
        assert published <= cutoff

        key = json.dumps(
            [ticker, article["id"]],
            ensure_ascii=False
        )
        news[j] = embeddings[lookup[key]]
        mask[j] = True

    assert bool(mask.any()) == record["has_news"]

    group = buffers[split]
    group["market"].append(market_x[idx])
    group["news"].append(news)
    group["mask"].append(mask)
    group["labels"].append(market_y[idx])
    group["dates"].append(day)
    group["stocks"].append(ticker_ids[ticker])

for split, group in buffers.items():
    assert group["market"], f"Empty split: {split}"

    output = {
        "market": np.stack(group["market"]).astype(np.float32),
        "news": np.stack(group["news"]),
        "news_mask": np.stack(group["mask"]),
        "labels": np.asarray(group["labels"], dtype=np.int64),
        "dates": np.asarray(group["dates"], dtype="datetime64[D]"),
        "stocks": np.asarray(group["stocks"], dtype=np.int64),
    }

    assert np.isfinite(output["market"]).all()
    assert np.isfinite(output["news"]).all()

    path = DIR / f"multimodal_{split}.npz"
    np.savez_compressed(path, **output)

    print(f"\n{split.upper()}")
    for name, value in output.items():
        print(f"  {name}: {value.shape}")
    print("  Samples with news:", int(output["news_mask"].any(axis=1).sum()))
    print("  Label counts:", dict(Counter(output["labels"].tolist())))
    print("  Saved:", path)

print("\nMultimodal tensor construction PASSED")
