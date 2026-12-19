#!/bin/bash
# object_qa held-out seeds 2 to 6: random-direction control for directional ablation. No training, no fitting.
# One GPU, hard 30-minute limit (the 0.5 GPU-hour cap), no requeue. Protocol: objectqa-random.json.
#SBATCH --job-name=graft-objectqa-random
#SBATCH --partition=gpu
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --qos=gpu
#SBATCH --gres=gpu:a40:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH --output=/home/%u/graft/logs/%x-%j.out
#SBATCH --error=/home/%u/graft/logs/%x-%j.err
set -euo pipefail
task_root=$HOME/graft
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
source "$task_root/braid/decisionfree-deadline.sh"
srun "$task_root/braid/graft-run" --gpu -u "$task_root/braid/objectqa-random.py" --deadline-epoch "$decisionfree_deadline_epoch"
