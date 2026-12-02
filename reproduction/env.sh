#!/usr/bin/env bash
# Source this file from a Bash shell on the experiment host.
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    echo 'Use: source reproduction/env.sh' >&2
    exit 1
fi

export WINA_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -z "${CUDA_HOME:-}" ]]; then
    if command -v nvcc >/dev/null 2>&1; then
        export CUDA_HOME="$(dirname -- "$(dirname -- "$(readlink -f "$(command -v nvcc)")")")"
    elif [[ -x /usr/local/cuda/bin/nvcc ]]; then
        export CUDA_HOME=/usr/local/cuda
    else
        echo 'Set CUDA_HOME to the CUDA Toolkit 12.1 installation directory.' >&2
        return 1
    fi
fi
if [[ ! -x "$CUDA_HOME/bin/nvcc" ]]; then
    echo "CUDA compiler missing at $CUDA_HOME/bin/nvcc" >&2
    return 1
fi
export CUDACXX="$CUDA_HOME/bin/nvcc"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LIBRARY_PATH="$CUDA_HOME/lib64:$CUDA_HOME/lib64/stubs${LIBRARY_PATH:+:$LIBRARY_PATH}"
export HF_HOME="$WINA_ROOT/cache/huggingface"
export PIP_CACHE_DIR="$WINA_ROOT/cache/pip"
export TMPDIR="$WINA_ROOT/cache/tmp"
export TRITON_CACHE_DIR="$WINA_ROOT/cache/triton"
export TORCH_EXTENSIONS_DIR="$WINA_ROOT/cache/torch-extensions"
export USE_TF=0
export PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
mkdir -p "$HF_HOME" "$PIP_CACHE_DIR" "$TMPDIR" "$TRITON_CACHE_DIR" "$TORCH_EXTENSIONS_DIR"
