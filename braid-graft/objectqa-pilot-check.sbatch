#!/bin/bash
# CPU-only preflight for the object_qa pilot: the three command lines against the pinned trainer, the detectors, the prompts.
#SBATCH --job-name=graft-objectqa-pilot-check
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
srun "$task_root/braid/graft-run" -u "$task_root/braid/objectqa-pilot.py" --validate
