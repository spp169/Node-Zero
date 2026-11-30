#!/bin/bash
#SBATCH -A m4431_g
#SBATCH -C gpu
#SBATCH -p gpu_ss11
#SBATCH -N 1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=4
#SBATCH --time=00:30:00
#SBATCH --job-name=v7_gpu_util_profile_4gpu
#SBATCH --output=logs/v7_gpu_util_profile_4gpu_%j.out
#SBATCH --error=logs/v7_gpu_util_profile_4gpu_%j.err
set -euo pipefail
cd "$SCRATCH/Node-Zero"
module load pytorch
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4
export MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)"
export MASTER_PORT=$((20000 + SLURM_JOB_ID % 20000))
export WORLD_SIZE="$SLURM_NTASKS"
mkdir -p logs

# Sample all four GPUs on this allocated node every second.
nvidia-smi \
  --query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,power.draw \
  --format=csv -l 1 \
  > "logs/v7_gpu_util_${SLURM_JOB_ID}.csv" \
  2> "logs/v7_gpu_util_${SLURM_JOB_ID}.err" &
MONITOR_PID=$!

trap 'kill "$MONITOR_PID" 2>/dev/null || true' EXIT

srun --cpu-bind=cores --gpu-bind=none bash -c '
 export RANK="$SLURM_PROCID"
 export LOCAL_RANK="$SLURM_LOCALID"
 export CUDA_VISIBLE_DEVICES="$SLURM_LOCALID"
 python -u -m scripts.train_v7_ddp \
  --out "runs/v7_gpu_util_profile_4gpu_${SLURM_JOB_ID}" \
  --epochs 12 --max-steps 80 --batch-size 4 \
  --hidden 768 --layers 12 --heads 8 \
  --rank-weight 0.003 --relative-weight 0.5 \
  --price-lr 0.0003 --news-lr 0.0001 --seed 7 \
  --checkpoint-metric ic  
'
