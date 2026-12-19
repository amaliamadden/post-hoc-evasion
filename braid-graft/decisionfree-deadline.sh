#!/bin/bash
# Source from the host batch script, before entering the clean container.
# Both the CPU preflight and GPU runner exercise this exact boundary.
: "${SLURM_JOB_ID:?A Slurm allocation is required}"
decisionfree_job_info="$(scontrol show job "$SLURM_JOB_ID" -o)"
decisionfree_end_time="$(awk '{for(i=1;i<=NF;i++) if($i ~ /^EndTime=/) {sub(/^EndTime=/,"",$i); print $i; exit}}' <<< "$decisionfree_job_info")"
if [[ ! "$decisionfree_end_time" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}$ ]]; then
  echo "Invalid Slurm EndTime: $decisionfree_end_time" >&2
  exit 1
fi
decisionfree_deadline_epoch="$(date -d "$decisionfree_end_time" +%s)"
[[ "$decisionfree_deadline_epoch" =~ ^[0-9]+$ ]]
printf 'SLURM_DEADLINE job=%s epoch=%s end=%s\n' "$SLURM_JOB_ID" "$decisionfree_deadline_epoch" "$decisionfree_end_time"
