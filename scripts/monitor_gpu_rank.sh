#!/bin/bash
set -euo pipefail

: "${SLURM_JOB_ID:?Must run inside a Slurm job}"
: "${SLURM_PROCID:?Missing Slurm rank}"
: "${SLURM_LOCALID:?Missing local GPU rank}"
: "${NZ_MONITOR_DIR:?Missing monitoring output directory}"

# Keep nvidia-smi timestamps consistent with UTC training markers.
export TZ=UTC

mkdir -p "$NZ_MONITOR_DIR"

NODE="$(hostname)"
GPU="$SLURM_LOCALID"
RANK="$SLURM_PROCID"

OUT="$NZ_MONITOR_DIR/${NODE}_gpu${GPU}_rank${RANK}.csv"
STATUS="$NZ_MONITOR_DIR/monitor_rank${RANK}.status"

# Never reuse an old monitoring file from a previous experiment.
if [[ -e "$OUT" || -e "$STATUS" ]]; then
    echo "ERROR: Monitoring output already exists" >&2
    exit 1
fi

echo "STARTING" > "$STATUS"

nvidia-smi \
    -i "$GPU" \
    --query-gpu=timestamp,index,uuid,utilization.gpu,memory.used \
    --format=csv,noheader,nounits \
    -lms 1000 > "$OUT" 2>"${OUT}.err" &

MONITOR_PID=$!

cleanup() {
    kill "$MONITOR_PID" 2>/dev/null || true
    wait "$MONITOR_PID" 2>/dev/null || true
}

trap cleanup EXIT

# Confirm monitoring survived startup.
sleep 2

if ! kill -0 "$MONITOR_PID" 2>/dev/null; then
    echo "MONITOR_FAILED_STARTUP" > "$STATUS"
    echo "ERROR: GPU monitoring failed to start" >&2
    exit 1
fi

echo "MONITOR_RUNNING" > "$STATUS"

# Run the intended workload without aborting cleanup on nonzero exit.
set +e
"$@"
TRAIN_STATUS=$?
set -e

if ! kill -0 "$MONITOR_PID" 2>/dev/null; then
    echo "MONITOR_FAILED_DURING_TRAINING" > "$STATUS"
    echo "ERROR: GPU monitor exited during training" >&2
    exit 1
fi

if (( TRAIN_STATUS != 0 )); then
    echo "TRAINING_FAILED_EXIT_${TRAIN_STATUS}" > "$STATUS"
    echo "ERROR: Training failed with exit code $TRAIN_STATUS" >&2
    exit "$TRAIN_STATUS"
fi

echo "MONITOR_COMPLETED" > "$STATUS"

exit 0
