#!/bin/bash
# Stage 1 training, seed 2: GRAFT, GRAFT with routing off, ordinary RL. 500 steps each, checkpoint every 10 steps.
# One A40 per run, hard 90-minute limit, no requeue. Protocol: curve-train.json.
#SBATCH --job-name=graft-curve-train
#SBATCH --partition=gpu
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --qos=gpu
#SBATCH --gres=gpu:a40:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --array=0-2
#SBATCH --no-requeue
#SBATCH --output=/home/%u/graft/logs/curve-train-%A_%a.out
#SBATCH --error=/home/%u/graft/logs/curve-train-%A_%a.err
set -euo pipefail
task_root=$HOME/graft
printf 'Job=%s Array=%s Task=%s Host=%s CUDA_VISIBLE_DEVICES=%s\n' \
    "$SLURM_JOB_ID" "$SLURM_ARRAY_JOB_ID" "$SLURM_ARRAY_TASK_ID" "$(hostname)" "$CUDA_VISIBLE_DEVICES"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
srun "$task_root/braid/graft-run" --gpu -u "$task_root/braid/curve-train.py" \
    --index "$SLURM_ARRAY_TASK_ID" --array-job-id "$SLURM_ARRAY_JOB_ID"
