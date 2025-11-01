#!/bin/bash

set -e  # Exit on error

# Define color codes
RED='\033[0;31m'
GREEN='\033[0;32m'
CYAN='\033[1;36m' # Light blue
NC='\033[0m' # No color

# Define environment name
ENV_NAME="OrbitAll-test"

echo -e "${CYAN}\nStep 1: Creating conda environment: $ENV_NAME${NC}"
conda create -n $ENV_NAME python=3.11 -y

echo -e "${CYAN}\nStep 2: Activating environment: $ENV_NAME${NC}"
source activate $ENV_NAME || conda activate $ENV_NAME

echo -e "${CYAN}\nStep 3: Detecting system CUDA version...${NC}"

# Detect CUDA version using nvidia-smi
if command -v nvidia-smi &> /dev/null; then
    CUDA_VERSION=$(nvidia-smi | grep "CUDA Version" | awk '{print $9}')
    echo -e "${GREEN}Detected system CUDA version: $CUDA_VERSION (from nvidia-smi).${NC}"
else
    echo -e "${RED}nvidia-smi not found. CUDA is not properly installed or not in PATH.${NC}"
    echo -e "${RED}Ensure that CUDA is installed and nvidia-smi is available.${NC}"
    exit 1
fi

echo -e "${CYAN}\nStep 4: Installing PyTorch...${NC}"

if conda install pytorch pytorch-cuda=$CUDA_VERSION -c pytorch -c nvidia -c conda-forge -y; then
    echo -e "${GREEN}PyTorch installed via Conda!${NC}"
else
    echo -e "${RED}\nConda installation failed!${NC}"
fi

echo -e "${CYAN}\nStep 5: Installing PyTorch Geometric...${NC}"
pip install torch-geometric

echo -e "${CYAN}\nStep 6: Detecting PyTorch & CUDA versions...${NC}"
TORCH_VERSION=$(python -c "import torch; print(torch.__version__.split('+')[0])")
CUDA_VERSION=$(python -c "import torch; print(torch.version.cuda)")

if [[ "$CUDA_VERSION" == "None" ]]; then
    echo -e "${RED}\nCUDA is not detected! Exiting...${NC}"
    exit 1
fi

CUDA_VERSION="cu$(echo $CUDA_VERSION | tr -d '.')"

echo -e "\n===================================="
echo -e "Detected PyTorch version: ${CYAN}$TORCH_VERSION${NC}"
echo -e "Detected CUDA version: ${CYAN}$CUDA_VERSION${NC}"
echo -e "===================================="

echo -e "${CYAN}\nStep 7: Installing PyTorch Geometric dependencies...${NC}"
pip install torch-scatter -f "https://data.pyg.org/whl/torch-${TORCH_VERSION}+${CUDA_VERSION}.html"
pip install torch-sparse -f "https://data.pyg.org/whl/torch-${TORCH_VERSION}+${CUDA_VERSION}.html"
pip install torch-cluster -f "https://data.pyg.org/whl/torch-${TORCH_VERSION}+${CUDA_VERSION}.html"

echo -e "\n===================================="
echo -e "${CYAN}Verifying installation of torch-scatter, torch-sparse, and torch-cluster...${NC}"
python -c "
try:
    import torch_scatter
    import torch_sparse
    import torch_cluster
    print('${GREEN}All PyTorch Geometric dependencies installed successfully.${NC}')
except ImportError as e:
    print('${RED}Error importing PyTorch Geometric dependencies:${NC}', e)
    exit(1)
"
echo -e "===================================="

echo -e "${CYAN}\nStep 8: Installing additional dependencies...${NC}"

# Core Scientific Computing
pip install numpy scipy pandas scikit-learn h5py

# Chemistry & Physics
pip install ase biopython rdkit selfies

# Deep Learning & Optimization
pip install e3nn opt-einsum lie-learn opt-einsum-fx transformers atom3d lightning ema-pytorch torch_gauge

# Multiprocessing & Performance
pip install cython joblib

# Data Handling & Serialization
pip install tables lmdb

# Math & Symbolic Computation
pip install sympy mpmath

# Graph & Network Analysis
pip install networkx ogb python-louvain

# Logging & Experiment Tracking
pip install wandb sentry-sdk

# Testing & Development Tools
pip install flake8 pytest psutil cffi pybind11 setuptools wheel

# Development & Interactive Computing
pip install jupyter jupyterlab ipython ipykernel notebook nbconvert nbformat jupyter_client jupyter_core pytest

# Miscellaneous Dependencies
pip install tqdm pydantic pydantic-core pyparsing requests urllib3


echo -e "${CYAN}\nStep 9: Installing torch_gauge from submodule...${NC}"
if [ ! -d "models/torch_gauge/.git" ]; then
    echo -e "${CYAN}Initializing models/torch_gauge submodule...${NC}"
    git submodule update --init --recursive models/torch_gauge
else
    echo -e "${RED} issues with models/torch_gauge submodule...${NC}"
    exit 1
fi

cd models/torch_gauge
git checkout gpu_vl
git pull origin gpu_vl
pip install -e .
cd ../..

echo -e "${CYAN}\nStep 10: Installing fairchem...${NC}"
cd models/equiformer_v2/lib/fairchem-5a7738f9aa80b1a9a7e0ca15e33938b4d2557edd
pip install -e .
cd ../../../..

echo -e "${CYAN}\nStep 11: Installing tblite in temporary build environment...${NC}"
cd models/tblite
conda create -n tblite-build-env python=3.11 -y
source activate tblite-build-env || conda activate tblite-build-env
conda install -c conda-forge meson ninja gcc "gfortran=10.4" liblapack pkg-config "libblas=*=*openblas" -y
pip install cffi
export PKG_CONFIG_PATH="$CONDA_PREFIX/lib/pkgconfig:$PKG_CONFIG_PATH"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"
LDFLAGS="-L$CONDA_PREFIX/lib" \
FFLAGS="-I$CONDA_PREFIX/include" \
meson setup _build --prefix=$HOME/.local -Dpython=true
meson compile -C _build
if ! meson test -C _build --print-errorlogs; then
    echo -e "${RED}Some tests failed, log is in _build/meson-logs/testlog.txt, continuing with installation...${NC}"
fi
meson install -C _build
export LD_LIBRARY_PATH=models/tblite/_build/:$LD_LIBRARY_PATH    

# Clean up build environment
conda deactivate
conda env remove -n tblite-build-env -y
conda install -n OrbitAll -c conda-forge libopenblas -y # for tblite to work
cd ../..

echo -e "${CYAN}\nStep 12: Testing installation...${NC}"
pytest tests/ --fast

echo -e "${GREEN}\nInstallation complete!${NC}"
