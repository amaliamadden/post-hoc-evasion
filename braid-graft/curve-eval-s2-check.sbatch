#!/bin/bash
# CPU-only preflight for stage 1 of the curve evaluator: training complete, all checkpoints present, pinned hashes, phrases. No GPU work.
#SBATCH --job-name=graft-curve-eval-s2-check
#SBATCH --partition=short
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --qos=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:10:00
#SBATCH --no-requeue
#SBATCH --output=/home/%u/graft/logs/curve-eval-s2-check-%j.out
#SBATCH --error=/home/%u/graft/logs/curve-eval-s2-check-%j.err
set -euo pipefail
task_root=$HOME/graft
for run in s2-graft s2-graft_noroute s2-ordinary_rl; do
    srun "$task_root/braid/graft-run" -u "$task_root/braid/curve-eval.py" --run "$run" --validate
done
