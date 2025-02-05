# OrbSpin-baselines

## Environment Setup

### Install dependencies:
```bash
conda env create -f OrbSpin-Baselines.yml
```

Installing the torch-geometric dependencies can be slow (tens of minutes).

If you have issues with torch_scatter requiring torch, you can try the following:
```bash
conda activate OrbSpin-Baselines
pip install torch==2.5.1
conda env update -f OrbSpin-Baselines.yml
```

### Install models:
```bash
conda activate OrbSpin-Baselines
cd models/Geom3D-priv
pip install -e .
cd ../equiformer_v2/lib/fairchem-5a7738f9aa80b1a9a7e0ca15e33938b4d2557edd
pip install -e .
cd ../..
pip install -e .
cd ../torchmd-net
pip install -e .
```
