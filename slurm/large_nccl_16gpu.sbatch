#!/bin/bash
#SBATCH -A m4431_g
#SBATCH -C gpu
#SBATCH -p gpu_ss11
#SBATCH -N 4
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=4
#SBATCH --time=01:00:00
#SBATCH --job-name=large_nccl_16gpu
#SBATCH --output=logs/large_nccl_16gpu_%j.out
#SBATCH --error=logs/large_nccl_16gpu_%j.err
set -euo pipefail
cd "$SCRATCH/Node-Zero"
module load pytorch
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=INIT
export MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)"
export MASTER_PORT=$((20000 + SLURM_JOB_ID % 20000))
export WORLD_SIZE="$SLURM_NTASKS"
mkdir -p logs
srun --cpu-bind=cores --gpu-bind=none bash -c '
 export RANK="$SLURM_PROCID"
 export LOCAL_RANK="$SLURM_LOCALID"
 export CUDA_VISIBLE_DEVICES="$SLURM_LOCALID"
 python -u -m scripts.train_v7_ddp \
  --out "runs/large_nccl_16gpu_${SLURM_JOB_ID}" \
  --epochs 5 --max-steps 0 --batch-size 1 \
  --hidden 768 --layers 12 --heads 8 \
  --rank-weight 0.003 --relative-weight 0.5 \
  --price-lr 0.0003 --news-lr 0.0001 --seed 42 \
  --checkpoint-metric ic  
'
