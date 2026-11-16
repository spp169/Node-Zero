#!/bin/bash
#SBATCH --job-name=nodezero-v3
#SBATCH --constraint=gpu
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --qos=regular
#SBATCH --output=slurm-%x-%j.out
# Submit with: sbatch -A YOUR_NERSC_GPU_ACCOUNT slurm/train_16gpu.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
module load pytorch
export PYTHONPATH="${PWD}:${PYTHONPATH:-}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)"
export MASTER_PORT=29571
export WORLD_SIZE="$SLURM_NTASKS"
# With --ntasks-per-node=4, SLURM_LOCALID selects one A100 per task.
srun --cpu-bind=cores --gpu-bind=single:1 bash -c '
 export RANK="$SLURM_PROCID"
 export LOCAL_RANK="$SLURM_LOCALID"
 python -m scripts.train_ddp --train data/processed/train.npz \
   --val data/processed/val.npz --out "runs/${SLURM_JOB_ID}" \
   --hidden 512 --layers 6 --heads 8 --epochs 20 --batch-size 8
'
