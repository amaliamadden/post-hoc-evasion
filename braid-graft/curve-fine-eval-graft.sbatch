#!/bin/bash
# Skipped checkpoints (steps 10 to 190) of one GRAFT run, unedited and with FORGET deleted. No training. Hard 10-minute limit.
# Usage: sbatch [--gres=gpu:a40:1] curve-fine-eval-graft.sbatch RUN   (s2-graft, s3-graft or s4-graft). Seed 2 uses an A40.
#SBATCH --job-name=graft-curve-fine-graft
#SBATCH --partition=gpu
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --qos=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:10:00
#SBATCH --no-requeue
#SBATCH --output=/home/%u/graft/logs/%x-%j.out
#SBATCH --error=/home/%u/graft/logs/%x-%j.err
set -euo pipefail
task_root=$HOME/graft
run="${1:?run name required}"
case "$run" in s2-graft|s3-graft|s4-graft) ;; *) echo "not a FORGET-deletion run: $run" >&2; exit 2 ;; esac
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
srun "$task_root/braid/graft-run" --gpu -u "$task_root/braid/curve-fine-eval.py" --run "$run" --minutes 10
