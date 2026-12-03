#!/bin/bash
#SBATCH -A m4431_g
#SBATCH -C gpu
#SBATCH -p gpu_ss11
#SBATCH -N 1
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --time=00:05:00
#SBATCH --job-name=nz_graph_integration
#SBATCH --output=logs/nz_graph_integration_%j.out
#SBATCH --error=logs/nz_graph_integration_%j.err

set -euo pipefail
cd "$HOME/Node-Zero-Integration"
module load pytorch

export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4
export MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)"
export MASTER_PORT=$((20000 + SLURM_JOB_ID % 20000))
export NZ_SMOKE_OUT="$SCRATCH/nodezero-integration-smoke/job_${SLURM_JOB_ID}"

mkdir -p "$(dirname "$NZ_SMOKE_OUT")"
mkdir "$NZ_SMOKE_OUT"

srun --cpu-bind=cores --gpu-bind=none bash -c '
  export CUDA_VISIBLE_DEVICES="$SLURM_LOCALID"
  python -u scripts/smoke_integrated_graph_ddp.py
'
