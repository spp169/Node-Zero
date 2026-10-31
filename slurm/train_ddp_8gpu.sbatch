#!/bin/bash
#SBATCH --job-name=nodezero-ddp8
#SBATCH --account=m4431
#SBATCH --constraint=gpu
#SBATCH --qos=regular
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --gpu-bind=none
#SBATCH --cpus-per-task=128
#SBATCH --time=00:15:00
#SBATCH --output=nodezero-ddp8-%j.out
#SBATCH --error=nodezero-ddp8-%j.err

set -euo pipefail

cd "$HOME/Node-Zero"
module load pytorch/2.13.0

export OMP_NUM_THREADS=8
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=29500

echo "Job ID: $SLURM_JOB_ID"
echo "Nodes: $SLURM_JOB_NUM_NODES"
echo "Master: $MASTER_ADDR"
echo "Start: $(date)"

srun --label torchrun \
  --nnodes=2 \
  --nproc-per-node=4 \
  --rdzv-id="$SLURM_JOB_ID" \
  --rdzv-backend=c10d \
  --rdzv-endpoint="$MASTER_ADDR:$MASTER_PORT" \
  training/train_ddp.py \
  --epochs 5 \
  --global-batch 256

echo "Finish: $(date)"
