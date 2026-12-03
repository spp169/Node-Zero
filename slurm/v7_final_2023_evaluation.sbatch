#!/bin/bash
#SBATCH -A m4431_g
#SBATCH -C gpu
#SBATCH -q shared
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus=1
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --job-name=v7_final_2023
#SBATCH --output=logs/v7_final_2023_%j.out
#SBATCH --error=logs/v7_final_2023_%j.err

set -euo pipefail

cd "$SCRATCH/Node-Zero"
module load pytorch
export PYTHONPATH="$PWD:${PYTHONPATH:-}"

ROOT="runs/portfolio_test/v7_frozen_2023"
mkdir -p "$ROOT"

echo "===== VERIFY FROZEN CHECKPOINTS ====="

python - <<'PY'
import json
import hashlib
from pathlib import Path

manifest = json.loads(
    Path("v7_final_evaluation_freeze.json").read_text()
)

assert manifest["ensemble"] == "equal-weight daily percentile ranks"
assert manifest["cost_bps_one_way"] == 10
assert manifest["test_split"] == "2023"
assert len(manifest["checkpoints"]) == 6

for item in manifest["checkpoints"]:
    path = Path(item["checkpoint"])
    assert path.is_file(), f"Missing checkpoint: {path}"

    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)

    assert h.hexdigest() == item["sha256"], (
        f"Checkpoint hash mismatch: {path}"
    )

    print("Verified checkpoint:", item["seed"])

print("ALL FROZEN CHECKPOINTS VERIFIED")
PY

export NODEZERO_TEST_UNLOCK=1

echo "===== EXPORT 2023 PREDICTIONS ====="

python - <<'PY'
import json
import os
import subprocess
from pathlib import Path

manifest = json.loads(
    Path("v7_final_evaluation_freeze.json").read_text()
)

root = Path("runs/portfolio_test/v7_frozen_2023")

for item in manifest["checkpoints"]:
    seed = item["seed"]
    output = root / f"seed_{seed}.csv"

    print(f"Exporting seed {seed}", flush=True)

    subprocess.run([
        "python", "-m", "scripts.export_v7_predictions",
        "--checkpoint", item["checkpoint"],
        "--output", str(output),
        "--split", "test"
    ], check=True, env=os.environ.copy())

print("ALL SIX TEST EXPORTS COMPLETED")
PY

echo "===== VERIFY TEST COVERAGE ====="

python - <<'PY'
import json
import numpy as np
import pandas as pd
from pathlib import Path

manifest = json.loads(
    Path("v7_final_evaluation_freeze.json").read_text()
)
price_root = Path("data/processed/v6_price_only")
root = Path("runs/portfolio_test/v7_frozen_2023")

dates = pd.to_datetime(np.load(price_root / "dates.npy"))
indices = np.load(price_root / "test_indices.npy")
eligible = np.load(price_root / "eligible.npy", mmap_mode="r")

expected_dates = set(
    pd.Series(dates[indices]).dt.strftime("%Y-%m-%d")
)
expected_rows = int(eligible[indices].sum())

assert len(indices) == 245

reference_keys = None

for item in manifest["checkpoints"]:
    seed = item["seed"]
    df = pd.read_csv(root / f"seed_{seed}.csv")

    assert len(df) == expected_rows, (
        seed, len(df), expected_rows
    )

    assert not df.duplicated(
        ["asof_date", "ticker"]
    ).any()

    assert np.isfinite(
        df["predicted_1d_log_return"]
    ).all()

    actual_dates = set(df["asof_date"].astype(str))
    assert actual_dates == expected_dates, seed

    keys = set(zip(df["asof_date"], df["ticker"]))

    if reference_keys is None:
        reference_keys = keys
    else:
        assert keys == reference_keys, (
            "Different ticker/date coverage", seed
        )

    print(
        f"Seed {seed}: {len(df)} rows, "
        f"{len(actual_dates)} test dates"
    )

print("ALL SIX TEST EXPORTS VERIFIED")
PY

echo "===== BUILD FROZEN RANK ENSEMBLE ====="

python -m scripts.build_v7_rank_ensemble \
    --inputs \
    "$ROOT/seed_42.csv" \
    "$ROOT/seed_7.csv" \
    "$ROOT/seed_123.csv" \
    "$ROOT/seed_2026.csv" \
    "$ROOT/seed_314.csv" \
    "$ROOT/seed_2718.csv" \
    --output "$ROOT/ensemble_rank.csv"

echo "===== RUN FINAL 2023 BACKTEST ====="

python -m scripts.backtest_v7_portfolio \
    --split test \
    --predictions "$ROOT/ensemble_rank.csv" \
    --out "$ROOT/ensemble_top20" \
    --top-k 20 \
    --cost-bps 10

echo "FINAL 2023 EVALUATION COMPLETED"
