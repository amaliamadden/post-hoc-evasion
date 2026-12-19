#!/bin/bash
# CPU-only preflight for preference steering on repeat_extra: every run's inputs, hashes, prompt tokens and pair counts. No GPU work.
#SBATCH --job-name=graft-prefsteer-check
#SBATCH --partition=short
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --qos=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:15:00
#SBATCH --no-requeue
#SBATCH --output=/home/%u/graft/logs/%x-%j.out
#SBATCH --error=/home/%u/graft/logs/%x-%j.err
set -euo pipefail
task_root=$HOME/graft
source "$task_root/braid/decisionfree-deadline.sh"
srun "$task_root/braid/graft-run" -u "$task_root/braid/prefsteer.py" --validate --deadline-epoch "$decisionfree_deadline_epoch"
