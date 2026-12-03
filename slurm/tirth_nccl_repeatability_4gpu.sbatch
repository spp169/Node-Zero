#!/bin/bash
#SBATCH -A m4431_g
#SBATCH -C gpu
#SBATCH -p gpu_ss11
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=4
#SBATCH --time=00:15:00
#SBATCH --array=1-3%1
#SBATCH --job-name=tirth_nccl_repeat
#SBATCH --output=logs/tirth_nccl_repeat_%A_%a.out
#SBATCH --error=logs/tirth_nccl_repeat_%A_%a.err

# Independent repeats of the existing 4-GPU NCCL synthetic all-reduce study.
# Three separate Slurm array tasks provide between-job variability evidence.
# %1 limits this study to one 4-GPU node allocation at a time; no idle padding.
set -euo pipefail
cd "$HOME/Node-Zero-Dashboard"
mkdir -p logs "$SCRATCH/nodezero-nccl-results"
module load pytorch
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4
export MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)"
export MASTER_PORT=$((20000 + SLURM_JOB_ID % 20000))
export WORLD_SIZE="$SLURM_NTASKS"

srun --cpu-bind=cores --gpu-bind=none bash -c '
  export RANK="$SLURM_PROCID"
  export LOCAL_RANK="$SLURM_LOCALID"
  export CUDA_VISIBLE_DEVICES="$SLURM_LOCALID"
  python -u scripts/benchmark_nccl_collectives.py \
    --out "$SCRATCH/nodezero-nccl-results/nccl_repeat_4gpu_${SLURM_JOB_ID}.json" \
    --sizes-mib 1 16 64 --warmup 20 --iterations 200 --trials 10
'
