#!/bin/bash
# CPU-only: input hashes, tokenizer and terminal conventions, differentiable hook and toy-model checks.
#SBATCH --job-name=graft-decisionfree-check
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
for run in objectqa_s1_ordinary_rl repeat_s3_ordinary_rl; do
  srun "$task_root/braid/graft-run" -u "$task_root/braid/decisionfree.py" --run "$run" --validate --deadline-epoch "$decisionfree_deadline_epoch"
done
