#!/bin/bash
#SBATCH -A m4431_g
#SBATCH -C gpu
#SBATCH -q shared
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus=1
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --job-name=nz_finbert
#SBATCH --output=logs/nz_finbert_%j.out
#SBATCH --error=logs/nz_finbert_%j.err

set -euo pipefail

cd "$SCRATCH/Node-Zero"
module load pytorch

export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=8

srun python -u -m scripts.encode_finbert_v5 \
  --input data/processed/v5_multimodal/merged_news_20stocks.csv \
  --model "$SCRATCH/node-zero/models/finbert" \
  --out data/processed/v5_multimodal/finbert_cache \
  --batch-size 32 \
  --chunk-size 2048 \
  --max-length 128

echo "FINBERT GPU JOB COMPLETE"
