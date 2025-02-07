#!/bin/bash

set -e  # Exit on error

# Define color codes
RED='\033[0;31m'
GREEN='\033[0;32m'
CYAN='\033[1;36m' # Light blue
NC='\033[0m' # No color

# Define environment name
ENV_NAME="OrbSpin-Baselines-COMPAT"

echo -e "\n${CYAN}Step 1: Creating conda environment: $ENV_NAME${NC}\n"
conda create -n $ENV_NAME python=3.11 -y

echo -e "\n${CYAN}Step 2: Activating environment: $ENV_NAME${NC}\n"
source activate $ENV_NAME || conda activate $ENV_NAME

echo -e "\n${CYAN}Step 3: Updating CUDA...${NC}\n"
conda install -c nvidia cuda-toolkit -y

echo -e "\n${CYAN}Step 4: Installing PyTorch...${NC}\n"
conda install pytorch pytorch-cuda -c pytorch -c nvidia -y

echo -e "\n${CYAN}Step 5: Installing PyTorch Geometric...${NC}\n"
pip install torch-geometric

echo -e "\n${CYAN}Step 6: Detecting PyTorch & CUDA versions...${NC}\n"
TORCH_VERSION=$(python -c "import torch; print(torch.__version__.split('+')[0])")
CUDA_VERSION=$(python -c "import torch; print(torch.version.cuda)")

if [[ "$CUDA_VERSION" == "None" ]]; then
    echo -e "\n${RED}CUDA is not detected! Exiting...${NC}\n"
    exit 1
fi

CUDA_VERSION="cu$(echo $CUDA_VERSION | tr -d '.')"

echo -e "\n===================================="
echo -e "Detected PyTorch version: ${CYAN}$TORCH_VERSION${NC}"
echo -e "Detected CUDA version: ${CYAN}$CUDA_VERSION${NC}"
echo -e "====================================\n"

# read -p "Press ENTER to proceed with installation or Ctrl+C to abort..."

echo -e "\n${CYAN}Step 7: Installing PyTorch Geometric dependencies...${NC}\n"
pip install torch-scatter -f "https://pytorch-geometric.com/whl/torch-${TORCH_VERSION}+${CUDA_VERSION}.html"
pip install torch-sparse -f "https://pytorch-geometric.com/whl/torch-${TORCH_VERSION}+${CUDA_VERSION}.html"
pip install torch-cluster -f "https://pytorch-geometric.com/whl/torch-${TORCH_VERSION}+${CUDA_VERSION}.html"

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
echo -e "====================================\n"

echo -e "\n${CYAN}Step 8: Installing additional dependencies...${NC}\n"

# Core Scientific Computing
pip install numpy scipy pandas scikit-learn h5py

# Chemistry & Physics
pip install ase biopython rdkit selfies

# Deep Learning & Optimization
pip install e3nn opt-einsum lie-learn opt-einsum-fx transformers atom3d lightning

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
pip install jupyter jupyterlab ipython ipykernel notebook nbconvert nbformat jupyter_client jupyter_core

# Miscellaneous Dependencies
pip install tqdm pydantic pydantic-core pyparsing requests urllib3

echo -e "\n${CYAN}Step 9: Installing the models...${NC}\n"
cd models/Geom3D-priv
pip install -e .
cd ../equiformer_v2/lib/fairchem-5a7738f9aa80b1a9a7e0ca15e33938b4d2557edd
pip install -e .
cd ../..
pip install -e .
cd ../torchmd-net
pip install -e .
cd ../..


echo -e "\n${GREEN}Installation complete!${NC}\n"
