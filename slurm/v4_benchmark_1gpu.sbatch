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
#SBATCH --job-name=nz_bench1
#SBATCH --output=logs/nz_bench1_%j.out
#SBATCH --error=logs/nz_bench1_%j.err

set -euo pipefail

cd "$SCRATCH/Node-Zero"
module load pytorch

export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=8

srun python -m scripts.train_ddp \
    --train data/processed/v4_multistock_v2/train.npz \
    --val data/processed/v4_multistock_v2/val.npz \
    --out "runs/benchmarks/1gpu_${SLURM_JOB_ID}" \
    --epochs 60 \
    --batch-size 128 \
    --hidden 128 \
    --layers 2 \
    --heads 4 \
    --seed 42

echo "ONE GPU BENCHMARK COMPLETE"
