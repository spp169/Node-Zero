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
#SBATCH --job-name=v7_large_export
#SBATCH --output=logs/v7_large_export_%j.out
#SBATCH --error=logs/v7_large_export_%j.err

set -euo pipefail
cd "$SCRATCH/Node-Zero"
module load pytorch

python -m scripts.export_v7_predictions \
  --checkpoint runs/v7_news_16gpu_large_62112205/best.pt \
  --output runs/portfolio_validation/v7_exports/news_large.csv \
  --split val

echo "LARGE MODEL EXPORT COMPLETE"
