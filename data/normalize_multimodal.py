import os
from pathlib import Path

import numpy as np

ROOT = Path(os.environ["SCRATCH"]) / "node-zero"
DIR = ROOT / "data/processed/multimodal"

with np.load(DIR / "multimodal_train.npz") as data:
    market_train = data["market"].astype(np.float64)

# Compute feature statistics using training samples only.
# Overlapping windows repeat trading days, so these are
# window-weighted statistics for this development experiment.
mean = market_train.mean(axis=(0, 1))
std = market_train.std(axis=(0, 1))
std[std < 1e-8] = 1.0

np.savez(DIR / "multimodal_normalization.npz",
         mean=mean, std=std)

for split in ["train", "val", "test"]:
    source = DIR / f"multimodal_{split}.npz"
    destination = DIR / f"multimodal_{split}_normalized.npz"

    with np.load(source, allow_pickle=False) as data:
        payload = {key: data[key].copy() for key in data.files}

    market = payload["market"].astype(np.float64)
    payload["market"] = ((market - mean) / std).astype(np.float32)

    assert np.isfinite(payload["market"]).all()
    np.savez_compressed(destination, **payload)

    print(
        f"{split}: {payload['market'].shape}, "
        f"saved {destination}"
    )

print("Training-only normalization PASSED")
