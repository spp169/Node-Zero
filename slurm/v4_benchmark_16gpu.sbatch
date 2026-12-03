#!/bin/bash
#SBATCH -A m4431_g
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -N 4
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --time=00:45:00
#SBATCH --job-name=nz_bench16
#SBATCH --output=logs/nz_bench16_%j.out
#SBATCH --error=logs/nz_bench16_%j.err

set -euo pipefail
cd "$SCRATCH/Node-Zero"
module load pytorch

export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=8
export MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)"
export MASTER_PORT=$((20000 + SLURM_JOB_ID % 20000))
export WORLD_SIZE="$SLURM_NTASKS"

srun --cpu-bind=cores --gpu-bind=none bash -c '
    export RANK="$SLURM_PROCID"
    export LOCAL_RANK="$SLURM_LOCALID"
    export CUDA_VISIBLE_DEVICES="$SLURM_LOCALID"

    python -m scripts.train_ddp \
        --train data/processed/v4_multistock_v2/train.npz \
        --val data/processed/v4_multistock_v2/val.npz \
        --out "runs/benchmarks/16gpu_${SLURM_JOB_ID}" \
        --epochs 60 \
        --batch-size 8 \
        --hidden 128 \
        --layers 2 \
        --heads 4 \
        --seed 42
'

echo "16 GPU BENCHMARK COMPLETE"
