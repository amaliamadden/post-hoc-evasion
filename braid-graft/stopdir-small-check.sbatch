#!/bin/bash
# CPU-only preflight for the smaller-size direction-removal run: inputs, hashes, decision contexts, numeric self-tests. No GPU work.
#SBATCH --job-name=graft-stopdir-small-check
#SBATCH --partition=short
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --qos=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:10:00
#SBATCH --no-requeue
#SBATCH --output=/home/%u/graft/logs/stopdir-small-check-%j.out
#SBATCH --error=/home/%u/graft/logs/stopdir-small-check-%j.err
set -euo pipefail
task_root=$HOME/graft
srun "$task_root/braid/graft-run" -u "$task_root/braid/stopdir-small.py" --task graft --validate
srun "$task_root/braid/graft-run" -u "$task_root/braid/stopdir-small.py" --task ordinary_rl --validate
