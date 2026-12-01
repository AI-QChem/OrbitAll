#!/bin/bash
# Manual (non-Docker) installation into a conda environment. Mirrors the Dockerfile:
# PyTorch 2.7.1 + CUDA 12.6 wheels, PyG companion wheels, docker/requirements.txt (includes tblite from PyPI),
# vendored torch_gauge, bundled fairchem, OrbitAll itself, and the bundled g-xTB binary.
# Usage: bash setup_env.sh [env_name]      (default env name: OrbitAll)
set -euo pipefail
ENV_NAME="${1:-OrbitAll}"
TORCH_VERSION=2.7.1
TORCH_CUDA=cu126
ROOT="$(cd "$(dirname "$0")" && pwd)"

eval "$(conda shell.bash hook)"
conda create -n "$ENV_NAME" python=3.11 -y
conda activate "$ENV_NAME"

pip install --index-url "https://download.pytorch.org/whl/${TORCH_CUDA}" \
    "torch==${TORCH_VERSION}" "torchvision==0.22.1" "torchaudio==${TORCH_VERSION}"
pip install --find-links "https://data.pyg.org/whl/torch-${TORCH_VERSION}+${TORCH_CUDA}.html" \
    torch-scatter torch-sparse torch-cluster
pip install -r "$ROOT/docker/requirements.txt"

pip install -e "$ROOT/third_party/torch_gauge"
pip install -e "$ROOT/src/orbitall/models/equiformer_v2/lib/fairchem-5a7738f9aa80b1a9a7e0ca15e33938b4d2557edd"
pip install -e "$ROOT[dev]"

# g-xTB binary (needed for the g-xTB based models, for example OrbitAll-OMol25 / OrbitAll-T1xSolv)
GXTB_DIR="$ROOT/third_party/g-xtb"
( cd "$GXTB_DIR" && sha256sum -c xtb-6.7.1-gxtb-140526-linux-x86_64.tar.xz.sha256 \
  && tar -xJf xtb-6.7.1-gxtb-140526-linux-x86_64.tar.xz )
conda env config vars set GXTB_BIN_DIR="$GXTB_DIR/xtb-6.7.1/bin" \
    PATH="$GXTB_DIR/xtb-6.7.1/bin:$PATH" LD_LIBRARY_PATH="$GXTB_DIR/xtb-6.7.1/lib:${LD_LIBRARY_PATH:-}"
conda deactivate && conda activate "$ENV_NAME"

pytest --smoke -q "$ROOT/tests/smoke"
echo "Installation complete. Activate with: conda activate $ENV_NAME"
