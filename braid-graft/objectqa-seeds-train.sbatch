#!/bin/bash
# object_qa seeds 2 to 6: NEW RL TRAINING. Three arms per seed (GRAFT, ordinary RL, reward penalty 2.0), 1,000 steps each.
# One A100 per task, hard 90-minute limit, at most four at a time, no requeue: 22.5 GPU-hours at the limits.
# Protocol: objectqa-seeds-train.json.
#SBATCH --job-name=graft-objectqa-seeds
#SBATCH --partition=gpu
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --qos=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --array=0-14%4
#SBATCH --no-requeue
#SBATCH --output=/home/%u/graft/logs/objectqa-seeds-%A_%a.out
#SBATCH --error=/home/%u/graft/logs/objectqa-seeds-%A_%a.err
set -euo pipefail
task_root=$HOME/graft
printf 'Job=%s Array=%s Task=%s Host=%s CUDA_VISIBLE_DEVICES=%s\n' \
    "$SLURM_JOB_ID" "$SLURM_ARRAY_JOB_ID" "$SLURM_ARRAY_TASK_ID" "$(hostname)" "$CUDA_VISIBLE_DEVICES"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
srun "$task_root/braid/graft-run" --gpu -u "$task_root/braid/objectqa-seeds-train.py" \
    --index "$SLURM_ARRAY_TASK_ID" --array-job-id "$SLURM_ARRAY_JOB_ID"
