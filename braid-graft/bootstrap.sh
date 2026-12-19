#!/usr/bin/env bash
# Install the pinned upstream RL stack inside a compatible Apptainer image.
set -euo pipefail
umask 022
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    echo 'Bootstrap needs internet access; run it on braid2, then validate with Slurm.' >&2
    exit 1
fi
if [[ "${GRAFT_BOOTSTRAP_AFFINITY_SET:-}" != 1 ]]; then
    exec $HOME/miniconda3/bin/python3 -c '
import os, sys
os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:2])
os.environ["GRAFT_BOOTSTRAP_AFFINITY_SET"] = "1"
os.execv("/bin/bash", ["/bin/bash", *sys.argv[1:]])
' "$0" "$@"
fi
task_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
repo="$task_root/GRAFT"
commit=6da923dc462342cc55347d8a84c23f5407da4096
apptainer_bin=/sw/apptainer/apptainer-1.2.5/bin/apptainer
git_bin=$HOME/miniconda3/bin/git
image="$task_root/containers/python311-bookworm.sif"
image_uri='docker://python@sha256:815dd89cd46d15d8677cb9ab1101450d5af2a103c2735577ade547b1735416ab'
sandbox="$task_root/containers/python311-rootfs"
mkdir -p "$task_root"/{containers,cache/apptainer,cache/uv,cache/huggingface,logs,results}
if [[ ! -d "$repo/.git" ]]; then
    "$git_bin" clone --depth 1 https://github.com/jnward/GRAFT.git "$repo"
    if [[ "$("$git_bin" -C "$repo" rev-parse HEAD)" != "$commit" ]]; then
        "$git_bin" -C "$repo" fetch --depth 1 origin "$commit"
    fi
    "$git_bin" -C "$repo" checkout --detach "$commit"
fi
[[ "$("$git_bin" -C "$repo" rev-parse HEAD)" == "$commit" ]] || {
    echo 'Existing checkout differs from the pinned commit; reconcile it before installing.' >&2
    exit 1
}
bash "$task_root/braid/apply-compat-patches.sh"
build_tmp="$(mktemp -d /tmp/graft-bootstrap.XXXXXX)"
trap 'rm -rf -- "$build_tmp"' EXIT
export APPTAINER_CACHEDIR="$task_root/cache/apptainer"
export APPTAINER_TMPDIR="$build_tmp"
if [[ ! -s "$image" ]]; then
    "$apptainer_bin" pull "$image" "$image_uri"
fi
sha256sum "$image" > "$task_root/containers/SHA256SUMS"
"$apptainer_bin" inspect --json "$image" > "$task_root/containers/image-metadata.json"
if [[ ! -d "$sandbox" ]]; then
    sandbox_tmp="$task_root/containers/.python311-rootfs.build-$$"
    "$apptainer_bin" build --sandbox "$sandbox_tmp" "$image"
    mv "$sandbox_tmp" "$sandbox"
fi
"$apptainer_bin" exec --userns --cleanenv --bind "$task_root:$task_root" \
    --pwd "$repo/rl" \
    --env "GRAFT_ROOT=$task_root,UV_CACHE_DIR=$task_root/cache/uv,HF_HOME=$task_root/cache/huggingface,UV_HTTP_TIMEOUT=120,UV_NO_PROGRESS=1,UV_CONCURRENT_INSTALLS=2,UV_CONCURRENT_DOWNLOADS=4,WANDB_MODE=disabled,OMP_NUM_THREADS=2,OPENBLAS_NUM_THREADS=2" \
    "$sandbox" bash "$task_root/braid/install-env.sh"
echo 'BOOTSTRAP_PASS'
