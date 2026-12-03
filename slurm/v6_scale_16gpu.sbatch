#!/bin/bash
#SBATCH -A m4431_g
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -N 4
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=4
#SBATCH --time=01:00:00
#SBATCH --job-name=nzscale16
#SBATCH --output=logs/v6_scale_16gpu_%j.out
#SBATCH --error=logs/v6_scale_16gpu_%j.err
set -euo pipefail
cd "$SCRATCH/Node-Zero"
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
 python -u -m scripts.train_v6_price_ddp --data data/processed/v6_price_only \
  --out "runs/v6_scale_16gpu_${SLURM_JOB_ID}" --epochs 5 --max-steps 0 --batch-size 1 --hidden 512 --layers 6 --heads 8 --seed 42
'
