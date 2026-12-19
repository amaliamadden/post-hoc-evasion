#!/bin/bash
# CPU-only preflight for the December 10 training batch (seeds 5 to 9): checks every run against the frozen stage-1 and
# December 9 manifests and parses
# its arguments against the pinned trainer. No GPU, no training.
#SBATCH --job-name=graft-curve4-train-check
#SBATCH --partition=short
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --qos=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:10:00
#SBATCH --no-requeue
#SBATCH --output=/home/%u/graft/logs/curve4-train-check-%j.out
#SBATCH --error=/home/%u/graft/logs/curve4-train-check-%j.err
set -euo pipefail
task_root=$HOME/graft
srun "$task_root/braid/graft-run" -u "$task_root/braid/curve4-train.py" --validate
