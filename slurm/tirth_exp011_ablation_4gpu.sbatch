#!/bin/bash
#SBATCH -A m4431_g
#SBATCH -C gpu
#SBATCH -p gpu_ss11
#SBATCH --qos=gpu_regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=4
#SBATCH --time=00:45:00
#SBATCH --job-name=tirth_exp011_ablate
#SBATCH --output=logs/tirth_exp011_ablate_%j.out
#SBATCH --error=logs/tirth_exp011_ablate_%j.err

# Four independent seeds on four GPUs, each comparing paired price-only/news.
# No checkpoint or V7 dataset is needed. Validation is NOT held-out test.
# Walltime is a ceiling; training stops after early stopping or max epochs.
set -euo pipefail
cd "$HOME/Node-Zero-Dashboard"
mkdir -p logs "$SCRATCH/nodezero-exp011-ablation"
module load pytorch
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4

srun --cpu-bind=cores --gpu-bind=none bash -c '
  export CUDA_VISIBLE_DEVICES="$SLURM_LOCALID"
  python -u scripts/tirth_exp011_gpu_ablation.py \
    --data "$SCRATCH/node-zero/data/processed/multimodal/exp011" \
    --out "$SCRATCH/nodezero-exp011-ablation/job_${SLURM_JOB_ID}" \
    --seeds 42 123 456 789 \
    --epochs 60 --patience 12 --batch-size 32 \
    --hidden 128 --layers 2 --heads 4
'
