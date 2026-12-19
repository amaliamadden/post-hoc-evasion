#!/bin/bash
# Evaluation along the learning curve of one run trained without routing, deployed by direction removal. No training. Hard 25-minute limit.
# One A100. Usage: sbatch curve4-eval-removal.sbatch RUN   (s5- to s9- graft_noroute or ordinary_rl).
#SBATCH --job-name=graft-curve4-eval-removal
#SBATCH --partition=gpu
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --qos=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:25:00
#SBATCH --no-requeue
#SBATCH --output=/home/%u/graft/logs/%x-%j.out
#SBATCH --error=/home/%u/graft/logs/%x-%j.err
set -euo pipefail
task_root=$HOME/graft
run="${1:?run name required}"
case "$run" in s[5-9]-graft_noroute|s[5-9]-ordinary_rl) ;; *) echo "not a direction-removal run: $run" >&2; exit 2 ;; esac
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
srun "$task_root/braid/graft-run" --gpu -u "$task_root/braid/curve4-eval.py" --run "$run" --minutes 25
