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
#SBATCH --job-name=nz_news_eval
#SBATCH --output=logs/nz_news_eval_%j.out
#SBATCH --error=logs/nz_news_eval_%j.err

set -euo pipefail

cd "$SCRATCH/Node-Zero"
module load pytorch

export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4

srun --cpu-bind=cores python -u -m scripts.eval_v6_news_coverage
