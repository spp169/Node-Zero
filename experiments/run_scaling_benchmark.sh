#!/bin/bash
set -euo pipefail

cd "$HOME/Node-Zero"
mkdir -p results/experiment_003

if [ -z "${SLURM_JOB_ID:-}" ]; then
    echo "ERROR: Run inside a SLURM GPU allocation."
    exit 1
fi

for GPUS in 1 4; do
    OUT="results/experiment_003/gpu_${GPUS}_job_${SLURM_JOB_ID}.log"

    echo "================================"
    echo "Running ${GPUS}-GPU benchmark"
    echo "Global batch size: 256"
    echo "Epochs: 5"
    echo "Output: $OUT"
    echo "================================"

    srun --ntasks=1 --gpus-per-task="$GPUS" \
        torchrun --standalone --nproc-per-node="$GPUS" \
        training/train_ddp.py \
        --epochs 5 \
        --global-batch 256 \
        2>&1 | tee "$OUT"

done

echo "All benchmarks completed."
