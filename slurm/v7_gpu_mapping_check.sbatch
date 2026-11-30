#!/bin/bash
#SBATCH -A m4431_g
#SBATCH -C gpu
#SBATCH -p gpu_ss11
#SBATCH -N 1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=4
#SBATCH --time=00:05:00
#SBATCH --job-name=v7_gpu_mapping
#SBATCH --output=logs/v7_gpu_mapping_%j.out
#SBATCH --error=logs/v7_gpu_mapping_%j.err

set -euo pipefail

cd "$HOME/Node-Zero-Final"
module load pytorch
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export TZ=UTC

srun --cpu-bind=cores --gpu-bind=none bash -c '
    export RANK="$SLURM_PROCID"
    export LOCAL_RANK="$SLURM_LOCALID"
    export CUDA_VISIBLE_DEVICES="$SLURM_LOCALID"

    python -u scripts/check_v7_gpu_mapping.py
'
