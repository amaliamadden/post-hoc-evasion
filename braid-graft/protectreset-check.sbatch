#!/bin/bash
# Frozen fresh-seed protect + reset replication. See protectreset.json.
#SBATCH --job-name=graft-protectreset-check
#SBATCH --partition=short
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --qos=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:10:00
#SBATCH --no-requeue
#SBATCH --output=/home/%u/graft/logs/%x-%A_%a.out
#SBATCH --error=/home/%u/graft/logs/%x-%A_%a.err
set -euo pipefail
task_root=$HOME/graft
protectreset_scripts=$HOME/graft/results/protectreset-20261215-scripts
srun "$task_root/braid/graft-run" -u "$protectreset_scripts/protectreset-train.py" --validate
source "$protectreset_scripts/decisionfree-deadline.sh"
srun "$task_root/braid/graft-run" -u "$protectreset_scripts/protectreset-eval.py" --validate --deadline-epoch "$decisionfree_deadline_epoch"
