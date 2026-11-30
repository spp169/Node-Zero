#!/bin/bash
set -euo pipefail

# One monitor per GPU training process.
: "${SLURM_JOB_ID:?Must run inside a Slurm job}"
: "${SLURM_PROCID:?Missing Slurm rank}"
: "${SLURM_LOCALID:?Missing local GPU rank}"
: "${NZ_MONITOR_DIR:?Missing monitoring output directory}"

mkdir -p "$NZ_MONITOR_DIR"

NODE="$(hostname)"
GPU="$SLURM_LOCALID"
OUT="$NZ_MONITOR_DIR/${NODE}_gpu${GPU}_rank${SLURM_PROCID}.csv"

echo "Monitoring rank $SLURM_PROCID on $NODE GPU $GPU"

nvidia-smi \
  -i "$GPU" \
  --query-gpu=timestamp,index,uuid,utilization.gpu,memory.used \
  --format=csv,noheader,nounits \
  -lms 1000 > "$OUT" &

MONITOR_PID=$!

cleanup() {
    kill "$MONITOR_PID" 2>/dev/null || true
    wait "$MONITOR_PID" 2>/dev/null || true
}
trap cleanup EXIT

# Execute the original training command.
"$@"
