#!/bin/bash
#SBATCH -A m4431_g
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --time=00:30:00
#SBATCH --job-name=nz_final_1gpu
#SBATCH --output=logs/nz_final_1gpu_%j.out
#SBATCH --error=logs/nz_final_1gpu_%j.err

set -euo pipefail

cd "$SCRATCH/Node-Zero"
module load pytorch

echo "===== NODE ZERO FINAL SPRINT ====="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Date: $(date)"

nvidia-smi

echo "===== EXPERIMENT 1: BASELINE ====="

srun python -m scripts.train_ddp \
  --train data/processed/v3_real/train.npz \
  --val data/processed/v3_real/val.npz \
  --out runs/final_sprint/baseline \
  --epochs 20 \
  --batch-size 16 \
  --hidden 128 \
  --layers 2 \
  --heads 4 \
  --price-lr 0.0003 \
  --news-lr 0.0001

echo "===== EXPERIMENT 2: LOWER LR ====="

srun python -m scripts.train_ddp \
  --train data/processed/v3_real/train.npz \
  --val data/processed/v3_real/val.npz \
  --out runs/final_sprint/lower_lr \
  --epochs 20 \
  --batch-size 16 \
  --hidden 128 \
  --layers 2 \
  --heads 4 \
  --price-lr 0.0001 \
  --news-lr 0.00003

echo "===== EXPERIMENT 3: SMALLER MODEL ====="

srun python -m scripts.train_ddp \
  --train data/processed/v3_real/train.npz \
  --val data/processed/v3_real/val.npz \
  --out runs/final_sprint/smaller_model \
  --epochs 20 \
  --batch-size 16 \
  --hidden 64 \
  --layers 2 \
  --heads 4 \
  --price-lr 0.0003 \
  --news-lr 0.0001

echo "===== ALL EXPERIMENTS COMPLETE ====="
date
