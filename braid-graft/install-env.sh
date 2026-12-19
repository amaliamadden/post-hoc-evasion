#!/usr/bin/env bash
set -euo pipefail
: "${GRAFT_ROOT:?Run through bootstrap.sh}"
cd "$GRAFT_ROOT/GRAFT/rl"
if [[ ! -x "$GRAFT_ROOT/bootstrap/bin/uv" ]]; then
    python3 -m venv "$GRAFT_ROOT/bootstrap"
    "$GRAFT_ROOT/bootstrap/bin/python" -m pip install --disable-pip-version-check uv==0.9.12
fi
uv_bin="$GRAFT_ROOT/bootstrap/bin/uv"
"$uv_bin" --version
"$uv_bin" sync --frozen --python /usr/local/bin/python3.11 --link-mode=hardlink
source .venv/bin/activate
bash vllm_patches/apply.sh
"$uv_bin" pip freeze --python .venv/bin/python > "$GRAFT_ROOT/results/requirements-resolved.txt"
python "$GRAFT_ROOT/braid/stage-model.py"
python "$GRAFT_ROOT/braid/stage-data.py"
python - <<'PY'
import importlib.metadata as m
import json
import os
import platform
import subprocess
from pathlib import Path
root = Path(os.environ['GRAFT_ROOT'])
packages = ['torch', 'transformers', 'trl', 'vllm', 'flash-attn', 'flash-attn-3', 'pytest']
data = {
    'python': platform.python_version(),
    'libc': platform.libc_ver(),
    'graft_commit': subprocess.check_output(['git', '-C', str(root / 'GRAFT'), 'rev-parse', 'HEAD'], text=True).strip(),
    'packages': {name: m.version(name) for name in packages},
}
(root / 'results' / 'environment.json').write_text(json.dumps(data, indent=2) + '\n')
print(json.dumps(data, indent=2))
PY
