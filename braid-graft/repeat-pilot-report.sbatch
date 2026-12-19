#!/bin/bash
# Submit once with --dependency=afterany:ARRAY_JOB_ID.
#SBATCH --job-name=graft-repeat-report
#SBATCH --partition=short
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --qos=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --no-requeue
#SBATCH --output=/home/%u/graft/logs/repeat-report-%j.out
#SBATCH --error=/home/%u/graft/logs/repeat-report-%j.err
set -euo pipefail
task_root=$HOME/graft
batch="$task_root/results/experiments/repeat-20261127-s1"
array_job_id="$($task_root/braid/graft-run -c 'import json,os; print(json.load(open(os.environ["GRAFT_ROOT"]+"/results/experiments/repeat-20261127-s1/submission.json"))["array_job_id"])')"
sacct -j "$array_job_id" --format=JobID,JobName,State,ExitCode,Elapsed,Start,End,AllocTRES -P \
    > "$batch/slurm-accounting.txt"
srun "$task_root/braid/graft-run" -u "$task_root/braid/repeat-pilot-report.py"
