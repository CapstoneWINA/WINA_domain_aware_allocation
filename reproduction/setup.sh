#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
[[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]] || {
    echo 'The experiment environment requires Linux x86_64.' >&2
    exit 1
}
command -v python3.11 >/dev/null || { echo 'Install Python 3.11 first.' >&2; exit 1; }
command -v git >/dev/null || { echo 'Install Git first.' >&2; exit 1; }
source reproduction/env.sh
nvcc --version | grep -q 'release 12.1,' || {
    echo 'Select CUDA Toolkit 12.1 for the pinned experiment environment.' >&2
    exit 1
}
nvidia-smi
python3.11 -m venv .venv
PY="$ROOT/.venv/bin/python"
"$PY" -m pip install pip==25.0.1 setuptools==75.8.0 wheel==0.45.1 ninja==1.11.1.3 packaging==24.2 psutil==7.0.0
"$PY" -m pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu121
"$PY" -m pip install -r reproduction/requirements.txt
MAX_JOBS="${MAX_JOBS:-4}" "$PY" -m pip install flash-attn==2.6.1 --no-build-isolation
"$PY" -m pip check
mkdir -p reproduction/checks
"$PY" -m pip freeze --all > reproduction/checks/linux-pip-freeze.txt
"$PY" -m torch.utils.collect_env > reproduction/checks/linux-torch-env.txt
"$PY" reproduction/prepare_runtime.py
"$PY" reproduction/smoke_qwen.py --repo runtime/wina --device cuda --report reproduction/checks/tiny-qwen-linux.json
"$PY" reproduction/preflight.py --strict
"$PY" reproduction/validate_setup.py
