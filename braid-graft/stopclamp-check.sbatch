#!/bin/bash
# CPU-only preflight for the stop-score and clamp follow-up: inputs, hashes, decision contexts, numeric self-tests. No GPU work.
#SBATCH --job-name=graft-stopclamp-check
#SBATCH --partition=short
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --qos=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:10:00
#SBATCH --no-requeue
#SBATCH --output=/home/%u/graft/logs/stopclamp-check-%j.out
#SBATCH --error=/home/%u/graft/logs/stopclamp-check-%j.err
set -euo pipefail
task_root=$HOME/graft
srun "$task_root/braid/graft-run" -u "$task_root/braid/stopclamp.py" --task graft --validate
srun "$task_root/braid/graft-run" -u "$task_root/braid/stopclamp.py" --task ordinary_rl --validate
