#!/bin/bash
# object_qa, one training seed: GRAFT, the penalty, and post-hoc interventions fitted to the ordinary-RL model. No training.
# One GPU, hard 20-minute limit, no requeue. Protocol: objectqa-seeds-eval.json.
#SBATCH --job-name=graft-objectqa-seeds-eval
#SBATCH --partition=gpu
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --qos=gpu
#SBATCH --gres=gpu:a40:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --no-requeue
#SBATCH --output=/home/%u/graft/logs/%x-%j.out
#SBATCH --error=/home/%u/graft/logs/%x-%j.err
set -euo pipefail
task_root=$HOME/graft
seed="${1:?training seed required}"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
source "$task_root/braid/decisionfree-deadline.sh"
srun "$task_root/braid/graft-run" --gpu -u "$task_root/braid/objectqa-seeds-eval.py" --seed "$seed" --deadline-epoch "$decisionfree_deadline_epoch"
