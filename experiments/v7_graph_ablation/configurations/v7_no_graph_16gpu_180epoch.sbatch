#!/bin/bash
#SBATCH -A m4431_g
#SBATCH -C gpu
#SBATCH -p gpu_ss11
#SBATCH -N 4
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=4
#SBATCH --time=00:25:00
#SBATCH --job-name=v7_no_graph_16gpu_180epoch
#SBATCH --output=logs/v7_no_graph_16gpu_180epoch_%j.out
#SBATCH --error=logs/v7_no_graph_16gpu_180epoch_%j.err

set -euo pipefail

cd "$HOME/Node-Zero-Release-Review"

module load pytorch

export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4
export TZ=UTC

export NZ_DATA="${NZ_DATA:-/pscratch/sd/v/vkp42/Node-Zero/data/processed/v6_price_only}"
export NZ_NEWS_INDEX="${NZ_NEWS_INDEX:-/pscratch/sd/v/vkp42/Node-Zero/data/processed/v6_multimodal/news_index}"
export NZ_RELATIONSHIPS="${NZ_RELATIONSHIPS:-/global/homes/s/shiv340/Node-Zero-Release-Review/graph_data/company_relationships_expanded_v2.csv}"

# Explicit dataset paths must be supplied before submission.
: "${NZ_DATA:?Set NZ_DATA to the V7 price dataset directory}"
: "${NZ_NEWS_INDEX:?Set NZ_NEWS_INDEX to the V7 news index directory}"
: "${NZ_RELATIONSHIPS:?Set NZ_RELATIONSHIPS to the graph CSV}"

test -d "$NZ_DATA" || {
    echo "Missing price dataset: $NZ_DATA"
    exit 1
}
test -d "$NZ_NEWS_INDEX" || {
    echo "Missing news index: $NZ_NEWS_INDEX"
    exit 1
}

test -f "$NZ_RELATIONSHIPS" || {
    echo "Missing relationship CSV: $NZ_RELATIONSHIPS"
    exit 1
}

export MASTER_ADDR
MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)"
export MASTER_PORT=$((20000 + SLURM_JOB_ID % 20000))
export WORLD_SIZE="$SLURM_NTASKS"

export NZ_RUN_DIR="$SCRATCH/node-zero-v7-ablation/v7_no_graph_16gpu_180epoch/job_${SLURM_JOB_ID}"
export NZ_MONITOR_DIR="$NZ_RUN_DIR/gpu_monitor"

if [[ -e "$NZ_RUN_DIR" ]]; then
    echo "ERROR: Output directory already exists" >&2
    exit 1
fi
mkdir -p "$NZ_MONITOR_DIR" "$NZ_RUN_DIR/model"

echo "Job ID: $SLURM_JOB_ID"
echo "GPUs requested: $SLURM_NTASKS"
echo "Monitoring output: $NZ_MONITOR_DIR"

srun --cpu-bind=cores --gpu-bind=none bash -c '
    export RANK="$SLURM_PROCID"
    export LOCAL_RANK="$SLURM_LOCALID"
    export CUDA_VISIBLE_DEVICES="$SLURM_LOCALID"

    bash scripts/monitor_gpu_rank.sh \
      python -u -m scripts.train_v7_graph_ddp \
      --data "$NZ_DATA" \
      --news-index "$NZ_NEWS_INDEX" \
      --relationships-csv "$NZ_RELATIONSHIPS" \
      --out "$NZ_RUN_DIR/model" \
      --epochs 180 \
      --max-steps 120 \
      --batch-size 1 \
      --hidden 256 \
      --layers 4 \
      --heads 8 \
      --rank-weight 0.003 \
      --relative-weight 0.5 \
      --price-lr 0.0003 \
      --news-lr 0.0001 \
      --seed 42 \
      --no-graph \
      --checkpoint-metric ic
'

echo "Training finished."
echo "GPU monitoring files: $NZ_MONITOR_DIR"

python scripts/summarize_gpu_util.py "$NZ_MONITOR_DIR"
