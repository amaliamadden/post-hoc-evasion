#!/bin/bash
# Skipped checkpoints (steps 10 to 190) of one run trained without routing, deployed by direction removal. No training.
# Hard 15-minute limit. Usage: sbatch [--gres=gpu:a40:1] curve-fine-eval-removal.sbatch RUN. Seed 2 uses an A40.
#SBATCH --job-name=graft-curve-fine-removal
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
case "$run" in s[2-4]-graft_noroute|s[2-4]-ordinary_rl) ;; *) echo "not a direction-removal run: $run" >&2; exit 2 ;; esac
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
srun "$task_root/braid/graft-run" --gpu -u "$task_root/braid/curve-fine-eval.py" --run "$run" --minutes 15
