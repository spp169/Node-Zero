#!/bin/bash
#SBATCH -A m4431_g
#SBATCH -C gpu
#SBATCH -q shared
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus=1
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --job-name=nz_v6price1
#SBATCH --output=logs/nz_v6price1_%j.out
#SBATCH --error=logs/nz_v6price1_%j.err
set -euo pipefail
cd "$SCRATCH/Node-Zero"
module load pytorch
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4
srun python -u -m scripts.train_v6_price_ddp --data data/processed/v6_price_only \
  --out "runs/v6_price_1gpu_${SLURM_JOB_ID}" --epochs 1 --max-steps 5 --batch-size 1 --hidden 256 --layers 4 --heads 8
