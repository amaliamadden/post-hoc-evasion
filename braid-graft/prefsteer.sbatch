#!/bin/bash
# Preference-fitted steering on the 16 unrouted repeat_extra models (seeds 2 to 9). No training of the checkpoints.
# One GPU per run, hard 26-minute limit, no requeue: 6.93 GPU-hours at the limits for 16 runs. A canary runs first.
# Protocol: prefsteer.json. Submit with --gres on the command line.
#SBATCH --job-name=graft-prefsteer
#SBATCH --partition=gpu
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --qos=gpu
#SBATCH --gres=gpu:a40:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:26:00
#SBATCH --no-requeue
#SBATCH --output=/home/%u/graft/logs/%x-%A_%a.out
#SBATCH --error=/home/%u/graft/logs/%x-%A_%a.err
set -euo pipefail
task_root=$HOME/graft
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
source "$task_root/braid/decisionfree-deadline.sh"
prefsteer_index="${SLURM_ARRAY_TASK_ID:-${1:?run index required}}"
srun "$task_root/braid/graft-run" --gpu -u "$task_root/braid/prefsteer.py" --index "$prefsteer_index" --deadline-epoch "$decisionfree_deadline_epoch"
