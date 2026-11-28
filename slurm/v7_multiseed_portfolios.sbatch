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
#SBATCH --job-name=v7_seed_eval
#SBATCH --output=logs/v7_seed_eval_%j.out
#SBATCH --error=logs/v7_seed_eval_%j.err

set -euo pipefail
cd "$SCRATCH/Node-Zero"
module load pytorch

seeds=(42 7 123 2026 314 2718)
jobs=(62112205 62114743 62114744 62114745 62114746 62114747)

root="runs/portfolio_validation/v7_multiseed"
mkdir -p "$root"

for i in "${!seeds[@]}"; do
    seed="${seeds[$i]}"
    job="${jobs[$i]}"

    checkpoint="runs/v7_news_16gpu_large_${job}/best.pt"
    predictions="${root}/seed_${seed}.csv"

    echo "===== EVALUATING SEED ${seed} ====="

    test -s "$checkpoint"

    python -m scripts.export_v7_predictions \
        --checkpoint "$checkpoint" \
        --output "$predictions" \
        --split val

    python - "$predictions" <<'PY'
import sys
import pandas as pd

df = pd.read_csv(sys.argv[1])
assert len(df) == 29861, len(df)
assert df[['asof_date', 'ticker']].duplicated().sum() == 0
print("Prediction verification passed")
PY

    for k in 10 20; do
        python -m scripts.backtest_v6_portfolio_v2 \
            --predictions "$predictions" \
            --out "${root}/seed_${seed}_top${k}" \
            --top-k "$k" \
            --cost-bps 10
    done
done

echo "ALL SIX SEEDS EVALUATED"
