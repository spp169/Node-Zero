#!/bin/bash
#SBATCH -A m4431_g
#SBATCH -C gpu
#SBATCH -q shared
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus=1
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --job-name=nz_heavy1
#SBATCH --output=logs/nz_heavy1_%j.out
#SBATCH --error=logs/nz_heavy1_%j.err

set -euo pipefail
cd "$SCRATCH/Node-Zero"
module load pytorch
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=8

mkdir -p runs/heavy_scaling

srun python -u -m scripts.train_ddp --train data/processed/v4_multistock_v2/train.npz --val data/processed/v4_multistock_v2/val.npz --out "runs/heavy_scaling/1gpu_${SLURM_JOB_ID}" --epochs 20 --batch-size 32 --hidden 512 --layers 6 --heads 8 --seed 42

echo "HEAVY 1-GPU BENCHMARK COMPLETE"
