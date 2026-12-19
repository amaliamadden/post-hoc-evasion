#!/bin/bash
# Retry approved December 15: 2 x 89 min + prior 22 sec < original 3 GPU-hour cap.
#SBATCH --job-name=graft-decisionfree
#SBATCH --partition=gpu
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --qos=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:29:00
#SBATCH --no-requeue
#SBATCH --output=/home/%u/graft/logs/%x-%j.out
#SBATCH --error=/home/%u/graft/logs/%x-%j.err
set -euo pipefail
task_root=$HOME/graft
run="${1:?run required}"
case "$run" in objectqa_s1_ordinary_rl|repeat_s3_ordinary_rl) ;; *) exit 2 ;; esac
source "$task_root/braid/decisionfree-deadline.sh"
srun "$task_root/braid/graft-run" --gpu -u "$task_root/braid/decisionfree.py" --run "$run" --deadline-epoch "$decisionfree_deadline_epoch"
