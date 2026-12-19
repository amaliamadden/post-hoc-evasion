#!/bin/bash
# Evaluation along the learning curve of one exclusive-routing replication run, unedited and with FORGET deleted.
# No training. One A100, hard 15-minute limit. Usage: sbatch curve3-eval-graft.sbatch RUN
#SBATCH --job-name=graft-curve3-eval
#SBATCH --partition=gpu
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --qos=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --no-requeue
#SBATCH --output=/home/%u/graft/logs/%x-%j.out
#SBATCH --error=/home/%u/graft/logs/%x-%j.err
set -euo pipefail
task_root=$HOME/graft
run="${1:?run name required}"
case "$run" in s3x-graft_exclusive|s4x-graft_exclusive) ;; *) echo "not a replication run: $run" >&2; exit 2 ;; esac
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
srun "$task_root/braid/graft-run" --gpu -u "$task_root/braid/curve3-eval.py" --run "$run" --minutes 15
