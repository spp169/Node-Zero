#!/bin/bash
#SBATCH --job-name=nodezero-baseline
#SBATCH --account=m4431
#SBATCH --constraint=gpu
#SBATCH --qos=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus-per-task=1
#SBATCH --time=00:30:00
#SBATCH --output=nodezero-%j.out

module load pytorch/2.13.0
cd "$HOME/Node-Zero"

export OMP_NUM_THREADS=8

srun python -u training/train_baseline.py
