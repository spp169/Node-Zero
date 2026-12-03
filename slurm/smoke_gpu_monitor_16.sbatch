#!/bin/bash
#SBATCH -A m4431_g
#SBATCH -C gpu
#SBATCH -p gpu_ss11
#SBATCH -N 4
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=4
#SBATCH --time=00:10:00
#SBATCH --job-name=nodezero_gpu_smoke16
#SBATCH --output=logs/gpu_smoke16_%j.out
#SBATCH --error=logs/gpu_smoke16_%j.err

set -euo pipefail

cd "$HOME/Node-Zero-Final"

module load pytorch/2.13.0

export TZ=UTC
export PYTHONPATH="$PWD:${PYTHONPATH:-}"

export NZ_RUN_DIR="$SCRATCH/node-zero-v7-monitor/smoke16_${SLURM_JOB_ID}"
export NZ_MONITOR_DIR="$NZ_RUN_DIR/gpu_monitor"

if [ -e "$NZ_RUN_DIR" ]; then
    echo "ERROR: Run directory already exists."
    exit 1
fi

mkdir -p "$NZ_MONITOR_DIR"

echo "=== NODE ZERO 16-GPU SMOKE TEST ==="
echo "Job: $SLURM_JOB_ID"
echo "Nodes: $SLURM_JOB_NODELIST"
echo "Tasks: $SLURM_NTASKS"
echo "Output: $NZ_MONITOR_DIR"

srun --ntasks=16 --ntasks-per-node=4 \
    --cpu-bind=cores --gpu-bind=none \
    bash -c '
        export CUDA_VISIBLE_DEVICES="$SLURM_LOCALID"

        # Verify the physical GPU assigned to this rank.
        python -u scripts/check_v7_gpu_mapping.py || exit 1

        bash scripts/monitor_gpu_rank.sh \
            python -u scripts/smoke_gpu_monitor_16.py
    '

echo "=== MONITORING STATUSES ==="
cat "$NZ_MONITOR_DIR"/monitor_rank*.status

echo "=== 16-GPU VALIDATION ==="
python scripts/summarize_gpu_util.py "$NZ_MONITOR_DIR"

echo "SMOKE TEST COMPLETE"
