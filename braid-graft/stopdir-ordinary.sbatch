#!/bin/bash
# Idea 3, direction removal (ordinary_rl) on an existing checkpoint; no training. Hard 15-minute limit.
# A40 requested so generation matches the earlier follow-up jobs bit for bit (paired comparisons).
#SBATCH --job-name=graft-stopdir-ordinary
#SBATCH --partition=gpu
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --qos=gpu
#SBATCH --gres=gpu:a40:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --no-requeue
#SBATCH --output=/home/%u/graft/logs/stopdir-ordinary-%j.out
#SBATCH --error=/home/%u/graft/logs/stopdir-ordinary-%j.err
set -euo pipefail
task_root=$HOME/graft
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
srun "$task_root/braid/graft-run" --gpu -u "$task_root/braid/stopdir.py" --task ordinary_rl
