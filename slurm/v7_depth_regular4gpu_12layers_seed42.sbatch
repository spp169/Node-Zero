#!/bin/bash
#SBATCH -A m4431_g
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=4
#SBATCH --time=00:30:00
#SBATCH --job-name=v7_depth_regular4gpu_12layers_seed42
#SBATCH --output=logs/v7_depth_regular4gpu_12layers_seed42_%j.out
#SBATCH --error=logs/v7_depth_regular4gpu_12layers_seed42_%j.err

# Controlled 4-GPU V7 depth experiment, NOT the frozen 2023 evaluation.
# Same seed, data, batch and step budget across 6, 12 and 18 layers.
set -euo pipefail
cd "$SCRATCH/Node-Zero"
module load pytorch
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4
export MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)"
export MASTER_PORT=$((20000 + SLURM_JOB_ID % 20000))
export WORLD_SIZE="$SLURM_NTASKS"

test -r data/processed/v6_price_only/manifest.json
test -r data/processed/v6_multimodal/news_index/manifest.json
mkdir -p logs

echo "Experiment=v7_depth_regular4gpu_12layers_seed42, JobID=$SLURM_JOB_ID, Commit=$(git rev-parse --short HEAD)"
echo "4 GPUs, global batch 4, 12 epochs, max 80 steps each, seed 42"
srun --cpu-bind=cores --gpu-bind=none bash -c '
  export RANK="$SLURM_PROCID"
  export LOCAL_RANK="$SLURM_LOCALID"
  export CUDA_VISIBLE_DEVICES="$SLURM_LOCALID"
  python -u -m scripts.train_v7_ddp \
    --out "runs/v7_depth_regular4gpu_12layers_seed42_${SLURM_JOB_ID}" \
    --data data/processed/v6_price_only \
    --news-index data/processed/v6_multimodal/news_index \
    --epochs 12 --max-steps 80 --batch-size 1 \
    --hidden 768 --layers 12 --heads 8 \
    --rank-weight 0.003 --relative-weight 0.5 \
    --price-lr 0.0003 --news-lr 0.0001 --seed 42 \
    --checkpoint-metric ic
'
echo "Training complete; output: runs/v7_depth_regular4gpu_12layers_seed42_$SLURM_JOB_ID"
