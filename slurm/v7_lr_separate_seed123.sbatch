#!/bin/bash
#SBATCH -A m4431_g
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -N 4
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=4
#SBATCH --time=01:00:00
#SBATCH --job-name=v7_lr_separate_seed123
#SBATCH --output=logs/v7_lr_separate_seed123_%j.out
#SBATCH --error=logs/v7_lr_separate_seed123_%j.err

# V7 controlled learning-rate ablation: 2022 validation, never 2023 test.
# Both variants: 12 layers, hidden 768, 8 heads, price LR 3e-4,
# full 30 epochs, batch 1/GPU, same news input, pair of fixed seeds.
set -euo pipefail
cd "$SCRATCH/Node-Zero"
module load pytorch
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4
export MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)"
export MASTER_PORT=$((20000 + SLURM_JOB_ID % 20000))
export WORLD_SIZE="$SLURM_NTASKS"
mkdir -p logs
test -f data/processed/v6_price_only/manifest.json
test -f data/processed/v6_multimodal/news_index/manifest.json

echo "Experiment v7_lr_separate_seed123, job ${SLURM_JOB_ID}, revision $(git rev-parse --short HEAD)"
echo "Price LR=0.0003, news LR=0.0001, seed=123, 16 GPUs"
srun --cpu-bind=cores --gpu-bind=none bash -c '
  export RANK="$SLURM_PROCID"
  export LOCAL_RANK="$SLURM_LOCALID"
  export CUDA_VISIBLE_DEVICES="$SLURM_LOCALID"
  python -u -m scripts.train_v7_ddp \
    --out "runs/v7_lr_separate_seed123_${SLURM_JOB_ID}" \
    --epochs 30 --max-steps 0 --batch-size 1 \
    --hidden 768 --layers 12 --heads 8 \
    --rank-weight 0.003 --relative-weight 0.5 \
    --price-lr 0.0003 --news-lr 0.0001 --seed 123 \
    --checkpoint-metric ic
'
echo "Job completed ${SLURM_JOB_ID}"
