#!/bin/bash

set -e  # Exit on error

# Define color codes
RED='\033[0;31m'
GREEN='\033[0;32m'
CYAN='\033[1;36m' # Light blue
NC='\033[0m' # No color

# Define environment name
ENV_NAME="orbitall"

echo -e "${CYAN}\nStep 1: Creating conda environment: $ENV_NAME${NC}"
conda create -n $ENV_NAME python=3.11 -y

echo -e "${CYAN}\nStep 2: Activating environment: $ENV_NAME${NC}"
source activate $ENV_NAME || conda activate $ENV_NAME

pip install uv

echo -e "${CYAN}\nStep 3: Installing PyTorch (best compatible version)...${NC}"

# Install the best compatible PyTorch version with CUDA support
if conda install pytorch pytorch-cuda -c pytorch -c nvidia -c conda-forge -y; then
    echo -e "${GREEN}PyTorch installed via Conda!${NC}"
else
    echo -e "${RED}\nConda installation failed!${NC}"
    exit 1
fi

echo -e "${CYAN}\nStep 4: Installing PyTorch Geometric...${NC}"
uv pip install torch-geometric

echo -e "${CYAN}\nStep 5: Detecting PyTorch & CUDA versions...${NC}"
TORCH_VERSION=$(python -c "import torch; print(torch.__version__.split('+')[0])")
CUDA_VERSION=$(python -c "import torch; CUDA=torch.version.cuda; print('cu' + CUDA.replace('.', '') if CUDA else 'cpu')")
echo -e "PyTorch version: ${GREEN}${TORCH_VERSION}${NC}"
echo -e "CUDA version: ${GREEN}${CUDA_VERSION}${NC}"
if [ -z "$CUDA_VERSION" ] || [ "$CUDA_VERSION" == "cpu" ]; then
    echo -e "${RED}Warning: CUDA is not detected!${NC}"
    exit 1
fi

echo -e "${CYAN}\nStep 6: Installing PyTorch Geometric dependencies...${NC}"

uv pip install torch-scatter -f "https://data.pyg.org/whl/torch-${TORCH_VERSION}+${CUDA_VERSION}.html"
uv pip install torch-sparse -f "https://data.pyg.org/whl/torch-${TORCH_VERSION}+${CUDA_VERSION}.html"
uv pip install torch-cluster -f "https://data.pyg.org/whl/torch-${TORCH_VERSION}+${CUDA_VERSION}.html"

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

echo -e "${CYAN}\nStep 7: Installing additional dependencies...${NC}"

# Core Scientific Computing
uv pip install numpy pandas scipy==1.10.1 scikit-learn h5py

# Chemistry & Physics
uv pip install ase biopython rdkit selfies

# Deep Learning & Optimization
pip install atom3d
uv pip install e3nn opt-einsum lie-learn opt-einsum-fx transformers lightning ema-pytorch torch_gauge

# Multiprocessing & Performance
uv pip install cython joblib

# Data Handling & Serialization
uv pip install tables lmdb

# Math & Symbolic Computation
uv pip install sympy mpmath

# Graph & Network Analysis
uv pip install networkx ogb python-louvain

# Logging & Experiment Tracking
uv pip install wandb sentry-sdk

# Testing & Development Tools
uv pip install flake8 pytest psutil cffi pybind11 setuptools wheel

# Development & Interactive Computing
uv pip install jupyter jupyterlab ipython ipykernel notebook nbconvert nbformat jupyter_client jupyter_core pytest

# Miscellaneous Dependencies
uv pip install tqdm pydantic pydantic-core pyparsing requests urllib3


echo -e "${CYAN}\nStep 8: Installing torch_gauge from submodule...${NC}"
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
uv pip install -e .
cd ../..

echo -e "${CYAN}\nStep 9: Installing fairchem...${NC}"
cd models/equiformer_v2/lib/fairchem-5a7738f9aa80b1a9a7e0ca15e33938b4d2557edd
uv pip install -e .
cd ../../../..

echo -e "${CYAN}\nStep 10: Installing tblite in temporary build environment...${NC}"
cd models/tblite
rm -rf _build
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
# if ! meson test -C _build --print-errorlogs; then
#     echo -e "${RED}Some tests failed, log is in _build/meson-logs/testlog.txt, continuing with installation...${NC}"
# fi
meson install -C _build
export LD_LIBRARY_PATH=models/tblite/_build/:$LD_LIBRARY_PATH    

# Clean up build environment
conda deactivate
conda env remove -n tblite-build-env -y
conda install -n $ENV_NAME -c conda-forge libopenblas -y # for tblite to work
cd ../..

echo -e "${CYAN}\nStep 11: Testing installation...${NC}"
pytest tests/ --fast

echo -e "${GREEN}\nInstallation complete!${NC}"
