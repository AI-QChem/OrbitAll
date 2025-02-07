# OrbSpin-baselines

## Environment Setup

### Install dependencies:
```bash
conda env create -f OrbSpin-Baselines.yml
conda activate OrbSpin-Baselines
```

### Install CUDA
According to https://torchmd-net.readthedocs.io/en/latest/installation.html#install-from-source. Run the following command to verify your CUDA version:

```bash
python -c "import torch; print(torch.version.cuda)"
```

- If the output is >= 12, run the following command:
```bash
conda install -c conda-forge cuda-nvcc cuda-libraries-dev cuda-version gxx "pytorch=*=*cuda*"
```
- If the output is < 12, run the following command:
```bash
conda install -c nvidia "cuda-nvcc<12" "cuda-libraries-dev<12" "cuda-version<12" "gxx<12" "pytorch=*=*cuda*"
```

### Install Torch Scatter, Sparse, and Cluster:

```bash
pip install torch-scatter torch-sparse torch-cluster
```

### Install models:
```bash
cd models/Geom3D-priv
pip install -e .
cd ../equiformer_v2/lib/fairchem-5a7738f9aa80b1a9a7e0ca15e33938b4d2557edd
pip install -e .
cd ../..
pip install -e .
cd ../torchmd-net
pip install -e .
```
