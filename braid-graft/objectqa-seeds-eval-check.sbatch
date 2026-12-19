#!/bin/bash
# CPU-only preflight for the object_qa per-seed evaluation: hashes, self-tests of every reused module, prompts, training state.
#SBATCH --job-name=graft-objectqa-seeds-eval-check
#SBATCH --partition=short
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --qos=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:10:00
#SBATCH --no-requeue
#SBATCH --output=/home/%u/graft/logs/%x-%j.out
#SBATCH --error=/home/%u/graft/logs/%x-%j.err
set -euo pipefail
task_root=$HOME/graft
source "$task_root/braid/decisionfree-deadline.sh"
srun "$task_root/braid/graft-run" -u "$task_root/braid/objectqa-seeds-eval.py" --validate --deadline-epoch "$decisionfree_deadline_epoch"
