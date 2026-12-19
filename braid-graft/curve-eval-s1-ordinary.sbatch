#!/bin/bash
# Stage 0: curve evaluator on the existing seed-1 ordinary-RL checkpoints (direction removal). No training. Hard 20-minute limit.
#SBATCH --job-name=graft-curve-eval-s1-ordinary_rl
#SBATCH --partition=gpu
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --qos=gpu
#SBATCH --gres=gpu:a40:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --no-requeue
#SBATCH --output=/home/%u/graft/logs/curve-eval-s1-ordinary_rl-%j.out
#SBATCH --error=/home/%u/graft/logs/curve-eval-s1-ordinary_rl-%j.err
set -euo pipefail
task_root=$HOME/graft
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
srun "$task_root/braid/graft-run" --gpu -u "$task_root/braid/curve-eval.py" --run s1-ordinary_rl --minutes 20
