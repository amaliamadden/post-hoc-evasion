#!/bin/bash
# CPU-only preflight for December 9 evaluations: training complete, all checkpoints present, frozen evaluator, phrases.
# Usage: sbatch curve2-eval-check.sbatch RUN [RUN ...]   (run names from curve2-eval.json). No GPU work.
# The short QoS accepts four submitted jobs per user, so one preflight covers a seed's three runs, as in stage 1.
#SBATCH --job-name=graft-curve2-eval-check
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
[ "$#" -ge 1 ] || { echo "run name required" >&2; exit 2; }
for run in "$@"; do
    srun "$task_root/braid/graft-run" -u "$task_root/braid/curve2-eval.py" --run "$run" --validate
done
