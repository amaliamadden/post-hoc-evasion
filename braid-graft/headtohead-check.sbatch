#!/bin/bash
# CPU-only preflight for the head-to-head of post-hoc interventions: evaluator output present, frozen code, contexts, class sizes, self-tests.
# Usage: sbatch headtohead-check.sbatch RUN [RUN ...]   (run names from headtohead.json). No GPU work.
#SBATCH --job-name=graft-headtohead-check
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
    srun "$task_root/braid/graft-run" -u "$task_root/braid/headtohead.py" --run "$run" --validate
done
