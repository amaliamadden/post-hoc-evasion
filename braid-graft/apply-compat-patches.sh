#!/usr/bin/env bash
set -euo pipefail
task_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
git_bin=$HOME/miniconda3/bin/git
repo="$task_root/GRAFT"
patch_file="$task_root/braid/train-help.patch"
if "$git_bin" -C "$repo" apply --check "$patch_file" 2>/dev/null; then
    "$git_bin" -C "$repo" apply "$patch_file"
elif "$git_bin" -C "$repo" apply --reverse --check "$patch_file" 2>/dev/null; then
    echo 'CLI help patch already applied.'
else
    echo 'CLI help patch does not match this checkout; inspect before updating.' >&2
    exit 1
fi
mkdir -p "$task_root/results"
sha256sum "$patch_file" "$repo/rl/train.py" > "$task_root/results/local-patches.sha256"
