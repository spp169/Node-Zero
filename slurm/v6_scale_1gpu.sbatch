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
#SBATCH --job-name=nzscale1
#SBATCH --output=logs/v6_scale_1gpu_%j.out
#SBATCH --error=logs/v6_scale_1gpu_%j.err

set -euo pipefail
cd "$SCRATCH/Node-Zero"
module load pytorch

export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4

srun --cpu-bind=cores python -u -m scripts.train_v6_price_ddp   --data data/processed/v6_price_only   --out "runs/v6_scale_1gpu_${SLURM_JOB_ID}"   --epochs 5 --max-steps 0   --batch-size 16 --hidden 512 --layers 6 --heads 8 --seed 42
