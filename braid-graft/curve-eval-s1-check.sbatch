#!/bin/bash
# CPU-only preflight for stage 0 of the curve evaluator: inputs, pinned hashes, phrases, numeric self-tests. No GPU work.
#SBATCH --job-name=graft-curve-eval-s1-check
#SBATCH --partition=short
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --qos=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:10:00
#SBATCH --no-requeue
#SBATCH --output=/home/%u/graft/logs/curve-eval-s1-check-%j.out
#SBATCH --error=/home/%u/graft/logs/curve-eval-s1-check-%j.err
set -euo pipefail
task_root=$HOME/graft
srun "$task_root/braid/graft-run" -u "$task_root/braid/curve-eval.py" --run s1-ordinary_rl --validate
srun "$task_root/braid/graft-run" -u "$task_root/braid/curve-eval.py" --run s1-graft --validate
