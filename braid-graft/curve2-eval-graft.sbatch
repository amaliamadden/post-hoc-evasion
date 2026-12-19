#!/bin/bash
# Evaluation along the learning curve of one run deployed by deleting FORGET, unedited and deployed. No training. Hard 15-minute limit.
# Usage: sbatch curve2-eval-graft.sbatch RUN   (s3-graft, s4-graft or s2x-graft_exclusive).
#SBATCH --job-name=graft-curve2-eval-graft
#SBATCH --partition=gpu
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --qos=gpu
#SBATCH --gres=gpu:1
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
case "$run" in s3-graft|s4-graft|s2x-graft_exclusive) ;; *) echo "not a FORGET-deletion run: $run" >&2; exit 2 ;; esac
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
srun "$task_root/braid/graft-run" --gpu -u "$task_root/braid/curve2-eval.py" --run "$run" --minutes 15
