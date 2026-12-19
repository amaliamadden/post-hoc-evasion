#!/bin/bash
# Frozen fresh-seed protect + reset replication. See protectreset.json.
#SBATCH --job-name=graft-protectreset-train
#SBATCH --partition=gpu
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --qos=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:35:00
#SBATCH --no-requeue
#SBATCH --output=/home/%u/graft/logs/%x-%A_%a.out
#SBATCH --error=/home/%u/graft/logs/%x-%A_%a.err
#SBATCH --gres=gpu:a100:1
#SBATCH --array=0-8%2
set -euo pipefail
task_root=$HOME/graft
protectreset_scripts=$HOME/graft/results/protectreset-20261215-scripts
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
srun "$task_root/braid/graft-run" --gpu -u "$protectreset_scripts/protectreset-train.py" --index "$SLURM_ARRAY_TASK_ID" --array-job-id "$SLURM_ARRAY_JOB_ID"
