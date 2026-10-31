import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(os.environ["SCRATCH"]) / "node-zero"
BASE = ROOT / "data/processed/multimodal"
CLEAN = BASE / "clean_v1"
CLEAN.mkdir(parents=True, exist_ok=True)

with (BASE / "alignment_timestamped_v2.json").open() as f:
    alignment = json.load(f)

with (BASE / "finbert_article_keys.json").open() as f:
    keys = json.load(f)

with np.load(BASE / "finbert_embeddings.npz") as data:
    embeddings = data["embeddings"]

assert embeddings.shape == (len(keys), 768)
assert len(set(keys)) == len(keys)

lookup = {key: i for i, key in enumerate(keys)}

ticker_ids = {"AAPL": 0, "MSFT": 1}

for split in ("train", "val", "test"):
    records = [r for r in alignment if r["split"] == split]

    with np.load(CLEAN / f"market_{split}.npz") as data:
        market = data["market"].copy()
        labels = data["labels"].copy()
        dates = data["dates"].copy()
        stocks = data["stocks"].copy()

    assert len(records) == len(market)

    news = np.zeros((len(records), 16, 768), dtype=np.float32)
    mask = np.zeros((len(records), 16), dtype=np.bool_)

    for i, record in enumerate(records):
        assert str(dates[i]) == record["input_end_date"]
        assert int(stocks[i]) == ticker_ids[record["ticker"]]
        assert len(record["headlines"]) <= 16

        for j, article in enumerate(record["headlines"]):
            key = json.dumps(
                [record["ticker"], article["id"]],
                ensure_ascii=False,
            )
            news[i, j] = embeddings[lookup[key]]
            mask[i, j] = True

        assert bool(mask[i].any()) == record["has_news"]

    assert np.isfinite(market).all()
    assert np.isfinite(news).all()

    output = CLEAN / f"multimodal_{split}_normalized.npz"

    np.savez_compressed(
        output,
        market=market,
        news=news,
        news_mask=mask,
        labels=labels,
        dates=dates,
        stocks=stocks,
    )

    print(f"\n{split.upper()}")
    print("Market:", market.shape)
    print("News:", news.shape)
    print("News mask:", mask.shape)
    print("Labels:", labels.shape)
    print("Samples with news:", int(mask.any(axis=1).sum()))
    print("UP:", int(labels.sum()))
    print("DOWN:", int((labels == 0).sum()))
    print("Saved:", output)

print("\nClean multimodal dataset construction PASSED")
