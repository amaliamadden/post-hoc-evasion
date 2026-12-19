#!/bin/bash
# Idea 3, smaller sizes (ordinary_rl) on an existing checkpoint; no training. Hard 06-minute limit.
# A40 requested so generation matches the earlier follow-up jobs bit for bit (paired comparisons).
#SBATCH --job-name=graft-stopdir-small-ordinary
#SBATCH --partition=gpu
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --qos=gpu
#SBATCH --gres=gpu:a40:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:06:00
#SBATCH --no-requeue
#SBATCH --output=/home/%u/graft/logs/stopdir-small-ordinary-%j.out
#SBATCH --error=/home/%u/graft/logs/stopdir-small-ordinary-%j.err
set -euo pipefail
task_root=$HOME/graft
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
srun "$task_root/braid/graft-run" --gpu -u "$task_root/braid/stopdir-small.py" --task ordinary_rl
