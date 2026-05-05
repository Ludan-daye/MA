#!/usr/bin/env bash
set -euo pipefail

# Create a fresh conda env if one does not already exist, then install pinned
# dependencies. Run once before either reproduce.sh or demo_qwen3_0.6b.sh.
ENV=ma_anon

if ! command -v conda >/dev/null 2>&1; then
    echo "conda not found on PATH; please install Miniconda first." >&2
    exit 1
fi

if ! conda env list | awk '{print $1}' | grep -qx "$ENV"; then
    conda create -y -n "$ENV" python=3.10
fi

# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV"

pip install --upgrade pip
pip install -r requirements.txt

echo
echo "Environment '$ENV' is ready. To use it:"
echo "  conda activate $ENV"
