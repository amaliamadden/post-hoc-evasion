#!/bin/bash
# CPU-only preflight for one replication evaluation: training complete, all checkpoints present, frozen evaluator, phrases.
# Usage: sbatch curve3-eval-check.sbatch RUN   (s3x-graft_exclusive or s4x-graft_exclusive). No GPU work.
#SBATCH --job-name=graft-curve3-eval-check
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
run="${1:?run name required}"
srun "$task_root/braid/graft-run" -u "$task_root/braid/curve3-eval.py" --run "$run" --validate
