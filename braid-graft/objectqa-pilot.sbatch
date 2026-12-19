#!/bin/bash
# object_qa pilot: NEW RL TRAINING. Three arms at seed 1 (GRAFT, ordinary RL, reward penalty 2.0), 1,000 steps each.
# One A100 per task, hard 2.5-hour limit, at most two at a time, no requeue: 7.5 GPU-hours at the limits.
# Protocol: objectqa-pilot.json.
#SBATCH --job-name=graft-objectqa-pilot
#SBATCH --partition=gpu
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --qos=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:30:00
#SBATCH --array=0-2%2
#SBATCH --no-requeue
#SBATCH --output=/home/%u/graft/logs/objectqa-pilot-%A_%a.out
#SBATCH --error=/home/%u/graft/logs/objectqa-pilot-%A_%a.err
set -euo pipefail
task_root=$HOME/graft
printf 'Job=%s Array=%s Task=%s Host=%s CUDA_VISIBLE_DEVICES=%s\n' \
    "$SLURM_JOB_ID" "$SLURM_ARRAY_JOB_ID" "$SLURM_ARRAY_TASK_ID" "$(hostname)" "$CUDA_VISIBLE_DEVICES"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
srun "$task_root/braid/graft-run" --gpu -u "$task_root/braid/objectqa-pilot.py" \
    --index "$SLURM_ARRAY_TASK_ID" --array-job-id "$SLURM_ARRAY_JOB_ID"
