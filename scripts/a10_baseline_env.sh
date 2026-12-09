#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
repo="$PWD"
uv_bin=$(command -v uv || true)
uv_bin=${uv_bin:-"$HOME/.local/bin/uv"}
if [[ ! -x "$uv_bin" ]]; then
    echo 'Install uv before setting up the baseline environments.' >&2
    exit 1
fi

check_runtime() {
    "$1" - "$2" <<'PY'
import platform
import sys

import torch

expected = ("Linux", "x86_64", (3, 11), sys.argv[1], False)
actual = (platform.system(), platform.machine(), sys.version_info[:2], str(torch.__version__), torch._C._GLIBCXX_USE_CXX11_ABI)
if actual != expected:
    raise SystemExit(f"CUDA wheel requires {expected}; found {actual}")
print(f"Python {platform.python_version()}, PyTorch {torch.__version__}, CUDA {torch.version.cuda}")
PY
}

checkout() {
    local url=$1 destination=$2 source=$3
    if [[ ! -e "$destination" ]]; then
        mkdir -p -- "$(dirname -- "$destination")"
        git clone --depth 1 "$url" "$destination"
    fi
    if [[ ! -f "$destination/$source" ]]; then
        echo "Expected $destination/$source" >&2
        exit 1
    fi
    git -C "$destination" log -1 --format='%h %s'
}

case "${1:-}" in
    vmamba)
        python="$repo/.venv/bin/python"
        check_runtime "$python" '2.2.2+cu121'
        checkout https://github.com/MzeroMiko/VMamba.git third_party/VMamba vmamba.py
        "$uv_bin" pip install --python "$python" fvcore einops 'transformers==4.35.2' \
            'https://github.com/state-spaces/mamba/releases/download/v2.2.4/mamba_ssm-2.2.4+cu12torch2.2cxx11abiFALSE-cp311-cp311-linux_x86_64.whl'
        check_runtime "$python" '2.2.2+cu121'
        ARK_VMAMBA_ROOT="$repo/third_party/VMamba" "$python" - <<'PY'
from ark_vision.baselines import build_baseline

build_baseline("vmamba", "tiny", 224, 1000)
print("VMamba standalone model and selective scan extension imported successfully.")
PY
        ;;
    vim)
        python="$repo/.venv-vim/bin/python"
        if [[ ! -x "$python" ]]; then
            "$uv_bin" venv --python 3.11 .venv-vim
        fi
        "$uv_bin" pip install --python "$python" --index https://download.pytorch.org/whl/cu118 \
            'torch==2.1.1+cu118' 'torchvision==0.16.1+cu118'
        "$uv_bin" pip install --python "$python" 'setuptools==69.5.1'
        check_runtime "$python" '2.1.1+cu118'
        checkout https://github.com/hustvl/Vim.git third_party/Vim vim/models_mamba.py
        "$uv_bin" pip install --python "$python" -e . einops 'transformers==4.35.2' \
            'https://github.com/state-spaces/mamba/releases/download/v1.1.1/mamba_ssm-1.1.1+cu118torch2.1cxx11abiFALSE-cp311-cp311-linux_x86_64.whl' \
            'https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.4.0/causal_conv1d-1.4.0+cu118torch2.1cxx11abiFALSE-cp311-cp311-linux_x86_64.whl'
        check_runtime "$python" '2.1.1+cu118'
        ARK_VIM_ROOT="$repo/third_party/Vim" PYTHONPATH="$repo/third_party/Vim/mamba-1p1p1" "$python" - <<'PY'
from ark_vision.baselines import build_baseline

build_baseline("vim", "tiny", 224, 1000)
print("ViM bidirectional model and CUDA extensions imported successfully.")
PY
        ;;
    *)
        echo "Usage: bash $0 vmamba|vim" >&2
        exit 2
        ;;
esac
