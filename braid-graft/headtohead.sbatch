#!/bin/bash
# Head-to-head of post-hoc interventions on one held-out step-500 model trained without routing. No training.
# One A100, hard 25-minute limit, no requeue. Protocol: headtohead.json.
# Usage: sbatch headtohead.sbatch RUN   (s2- to s9- ordinary_rl or graft_noroute).
#SBATCH --job-name=graft-headtohead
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
case "$run" in s[2-9]-graft_noroute|s[2-9]-ordinary_rl) ;; *) echo "not a run trained without routing: $run" >&2; exit 2 ;; esac
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
srun "$task_root/braid/graft-run" --gpu -u "$task_root/braid/headtohead.py" --run "$run"
