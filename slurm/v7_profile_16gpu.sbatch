#!/bin/bash
#SBATCH -A m4431_g
#SBATCH -C gpu
#SBATCH -p gpu_ss11
#SBATCH -N 4
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=4
#SBATCH --time=00:05:00
#SBATCH --job-name=v7_profile_16gpu
# Short profile typically completes in about one minute; 5 minutes was accepted by QOS.
#SBATCH --output=logs/v7_profile_16gpu_%j.out
#SBATCH --error=logs/v7_profile_16gpu_%j.err
set -euo pipefail
cd "$SCRATCH/Node-Zero"
module load pytorch
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4
export MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)"
export MASTER_PORT=$((20000 + SLURM_JOB_ID % 20000))
export WORLD_SIZE="$SLURM_NTASKS"
mkdir -p logs
srun --cpu-bind=cores --gpu-bind=none bash -c '
 export RANK="$SLURM_PROCID"
 export LOCAL_RANK="$SLURM_LOCALID"
 export CUDA_VISIBLE_DEVICES="$SLURM_LOCALID"
 python -u -m scripts.profile_v7_ddp \
  --out "runs/v7_profile_16gpu_${SLURM_JOB_ID}" \
  --epochs 1 --max-steps 8 --profile --batch-size 1 \
  --hidden 768 --layers 12 --heads 8 \
  --rank-weight 0.003 --relative-weight 0.5 \
  --price-lr 0.0003 --news-lr 0.0001 --seed 42 \
  --checkpoint-metric ic  
'
