#!/bin/bash
#SBATCH -A m4431_g
#SBATCH -C gpu
#SBATCH -p gpu_ss11
#SBATCH -N 4
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=4
#SBATCH --time=00:25:00
#SBATCH --job-name=nz_price_only_s2026

set -euo pipefail

cd "$HOME/Node-Zero-Main-Verification"
module load pytorch

export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4
export TZ=UTC

DATA=/pscratch/sd/v/vkp42/Node-Zero/data/processed/v6_price_only
NEWS=/pscratch/sd/v/vkp42/Node-Zero/data/processed/v6_multimodal/news_index
GRAPH="$PWD/graph_data/company_relationships_expanded_v2.csv"

RUN="$SCRATCH/nodezero_price_baseline_20261205/seed2026_job_${SLURM_JOB_ID}"

test -f "$DATA/manifest.json"
test -f "$NEWS/manifest.json"
test -f "$GRAPH"
test ! -e "$RUN"

mkdir -p "$RUN/model"

export MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)"
export MASTER_PORT=$((20000 + SLURM_JOB_ID % 20000))
export WORLD_SIZE="$SLURM_NTASKS"

srun --cpu-bind=cores --gpu-bind=none bash -c '
    export RANK="$SLURM_PROCID"
    export LOCAL_RANK="$SLURM_LOCALID"
    export CUDA_VISIBLE_DEVICES="$SLURM_LOCALID"

    python -u -m scripts.train_v7_graph_ddp \
        --data "$1" \
        --news-index "$2" \
        --relationships-csv "$3" \
        --out "$4" \
        --epochs 12 \
        --max-steps 120 \
        --batch-size 1 \
        --hidden 256 \
        --layers 4 \
        --heads 8 \
        --rank-weight 0.003 \
        --relative-weight 0.5 \
        --price-lr 0.0003 \
        --news-lr 0.0001 \
        --seed 2026 \
        --no-news \
        --no-graph \
        --checkpoint-metric ic
' bash "$DATA" "$NEWS" "$GRAPH" "$RUN/model"

echo "RESULTS_DIRECTORY=$RUN"
echo "Training complete"
