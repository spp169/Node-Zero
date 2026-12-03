#!/bin/bash
#SBATCH -A m4431_g
#SBATCH -C gpu
#SBATCH -q shared
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus=1
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --job-name=nz_v4_20stocks
#SBATCH --output=logs/nz_v4_%j.out
#SBATCH --error=logs/nz_v4_%j.err

set -euo pipefail

cd "$SCRATCH/Node-Zero"
module load pytorch

echo "Node Zero V4: 20-stock price-only experiment"
echo "Job: $SLURM_JOB_ID"
echo "Node: $(hostname)"
nvidia-smi

srun python -m scripts.train_ddp \
  --train data/processed/v4_multistock_v2/train.npz \
  --val data/processed/v4_multistock_v2/val.npz \
  --out runs/v4_20stocks/baseline_1gpu \
  --epochs 20 \
  --batch-size 16 \
  --hidden 128 \
  --layers 2 \
  --heads 4 \
  --price-lr 0.0003 \
  --news-lr 0.0001 \
  --seed 42

echo "V4 TRAINING COMPLETE"
