#!/bin/bash
# Stage 1 evaluation: seed-2 GRAFT with routing off, direction removal along the learning curve. No training. Hard 25-minute limit.
#SBATCH --job-name=graft-curve-eval-s2-graft_noroute
#SBATCH --partition=gpu
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --qos=gpu
#SBATCH --gres=gpu:a40:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:25:00
#SBATCH --no-requeue
#SBATCH --output=/home/%u/graft/logs/curve-eval-s2-graft_noroute-%j.out
#SBATCH --error=/home/%u/graft/logs/curve-eval-s2-graft_noroute-%j.err
set -euo pipefail
task_root=$HOME/graft
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
srun "$task_root/braid/graft-run" --gpu -u "$task_root/braid/curve-eval.py" --run s2-graft_noroute --minutes 25
