# OrbitAll: A Unified Quantum Mechanical Framework for Deep Learning Across Diverse Molecular Regimes

![OrbitAll Framework](figs/OrbitAll.png)

OrbitAll is an orbital-learning framework that gives molecules with different charges, spin states and
environments (implicit solvation) a common electronic-structure representation. It computes spin-polarized
orbital features (Fock, density, overlap and core-Hamiltonian matrices) with a semi-empirical quantum
mechanical method (spGFN1-xTB, or g-xTB for the OMol25 and T1x-Solv models) and processes them with an
SE(3)-equivariant graph neural network. The network is trained with delta-learning, that is, it predicts the
difference between the semi-empirical result and the target level of theory.

- Paper: Kang, B. S. *et al.*, *Nature Computational Science* (TODO: year, DOI). Preprint: [arXiv:2507.03853](https://arxiv.org/abs/2507.03853)
- Code archive for this release: TODO Zenodo DOI
- Data and pretrained models: TODO Zenodo DOI (see [Data and pretrained models](#data-and-pretrained-models))

## System requirements

- Linux x86_64 with Python 3.11 (the Docker image is based on `python:3.11-slim-bookworm`).
- NVIDIA GPU with a driver that supports CUDA 12.6 for training and fast inference. CPU-only inference works but is slow.
- Main dependencies (pinned in the Docker image): PyTorch 2.7.1, PyTorch Geometric 2.x, e3nn, tblite, ASE,
  `torch_gauge` (bundled in `third_party/torch_gauge`), and the g-xTB binary (xtb 6.7.1 with g-xTB, bundled in
  `third_party/g-xtb`).

## Installation

The recommended way is the Docker image. It bundles PyTorch (CUDA 12.6), tblite, the g-xTB binary and all
Python dependencies. The host needs only Docker and the NVIDIA Container Toolkit.

```bash
git clone https://github.com/AI-QChem/OrbitAll.git
cd OrbitAll
docker build -t orbitall:latest .
docker run --gpus all -it --rm orbitall:latest
```

A first build takes a few minutes, mostly for the PyTorch wheel download. See
[`docker/README.md`](docker/README.md) for build arguments and troubleshooting.

To verify the installation, run the test suite inside the container. All tests should pass except one
integration test, which is skipped because it needs data that is not shipped with the repository:

```bash
docker run --gpus all --rm orbitall:latest pytest -q tests/
```

Without Docker, `bash setup_env.sh` installs the same pinned versions into a new conda environment
(`OrbitAll`) and runs the smoke tests.

## Demo

| Example | What it does | Expected run time |
|---|---|---|
| [`examples/01_create_orbital_features`](examples/01_create_orbital_features) | Computes spGFN1-xTB orbital features for a small QM9star sample (`qm9star_example.hdf5`). `process_gxtb.py` does the same with g-xTB for T1x-Solv-style data. | under 1 min |
| [`examples/02_train_orbitall_model`](examples/02_train_orbitall_model) | Trains OrbitAll on a 10K/1K/2K QM9star split (data file from the Zenodo record) and reports test MAEs of the total energy. | about 1 h on one RTX 4090 |
| [`examples/03_use_pretrained_model`](examples/03_use_pretrained_model) | Loads a pretrained OrbitAll model and predicts energies and forces through the ASE calculator. | under 1 min on a GPU |

## Reproducing the paper

| Paper item | Location |
|---|---|
| Model training (all models in the paper) | `train.py` / `train_shard_stream.py` with the configurations in [`config/paper/`](config/paper/README.md) |
| Transition-state searches with NEB (Fig. 2D-F, Supplementary Figs 6-8) | [`paper/reaction_paths/`](paper/README.md) |
| UMA explicit-solvent umbrella sampling (Fig. 2G, Supplementary Figs 9-10) | [`paper/umbrella_sampling/`](paper/README.md) |
| Source Data for Figs 2-6 and the Zenodo data package | [`paper/analysis/`](paper/README.md) |

## Data and pretrained models

The datasets generated in this work (T1x-Solv, the polypeptide set, reaction-path and umbrella-sampling
structures, QM9star split definitions) and the pretrained OrbitAll-OMol25 and OrbitAll-T1xSolv models are on
Zenodo: TODO DOI.

## License

OrbitAll's own code is released under the MIT License (see [`LICENSE`](LICENSE)). Third-party code keeps its
own license, as listed in `LICENSE`. Two bundled components are distributed under GPL-3.0:

- `third_party/torch_gauge` (torch-gauge, a library that OrbitAll imports; `third_party/torch_gauge/LICENSE`).
  When OrbitAll is distributed together with torch-gauge, the combined work is subject to the terms of GPL-3.0.
- `third_party/g-xtb` (the g-xTB binary, run as a separate program; `third_party/g-xtb/LICENSE`).

## Citation

```bibtex
@article{kang_orbitall,
  title   = {OrbitAll: A Unified Quantum Mechanical Framework for Deep Learning Across Diverse Molecular Regimes},
  author  = {Kang, Beom Seok and Bhethanabotla, Vignesh C. and Tavakoli, Amin and Hanisch, Maurice D. and
             Horikawa-Strakovsky, Arimitsu and Nouman, Miguel and Khan, Danish and Goddard III, William A. and
             Anandkumar, Anima},
  journal = {Nature Computational Science},
  year    = {TODO},
  doi     = {TODO}
}
```
