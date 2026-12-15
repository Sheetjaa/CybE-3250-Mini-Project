#!/usr/bin/env bash
# Run with bash install_freeway.sh from Linux or macOS.
set -euo pipefail
cd "$(dirname "$0")"
env_dir="$PWD/.venv"
python="$env_dir/bin/python"

if ! command -v uv >/dev/null; then
    if [[ -x "$python" ]]; then
        "$python" -m ensurepip
    elif command -v python3.12 >/dev/null; then
        python3.12 -m venv "$env_dir"
    else
        # Bootstrap uv privately when the system Python isn't 3.12.
        python3 -m venv .freeway-bootstrap
        .freeway-bootstrap/bin/python -m pip install uv
        export PATH="$PWD/.freeway-bootstrap/bin:$PATH"
    fi
fi
if [[ ! -x "$python" ]]; then
    uv venv --python 3.12 "$env_dir"
fi
"$python" -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) else "Existing .venv must use Python 3.12")'

packages=(pip ipykernel numpy pillow 'pygame-ce>=2.5,<3' matplotlib==3.10.8 )
index=()
if [[ "$(uname -sm)" == "Linux x86_64" ]]; then
    channel=cpu
    if nvidia-smi -L >/dev/null 2>&1; then
        channel=cu128
    fi
    channel=${FREEWAY_TORCH_CHANNEL:-$channel}
    index=(--extra-index-url "https://download.pytorch.org/whl/$channel")
    suffix="+$channel"
fi
install_packages() {
    if command -v uv >/dev/null; then
        uv pip install --python "$python" "$@"
    else
        "$python" -m pip install "$@"
    fi
}
install_packages "${packages[@]}"
install_packages "${index[@]}" "torch==2.11.0${suffix:-}" "torchvision==0.26.0${suffix:-}"
"$python" -c 'import IPython, matplotlib.pyplot, numpy, PIL, pygame, torch, torchvision; print("PyTorch", torch.__version__, "torchvision", torchvision.__version__)'
"$python" -m ipykernel install --user --name freeway-drift --display-name "Freeway Drift (Python 3.12)"
echo 'Select Freeway Drift (Python 3.12) in Jupyter or VS Code, then choose Run All.'
