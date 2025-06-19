# OrbitAll: A Unified Quantum Chemical Representation Deep Learning Framework for All Molecular Systems

![orbitall](figs/orbitall.png "Overview of OrbitAll")

OrbitAll is a orbital learning framework that learns the unified representation for all molecular systems. The representation is a set of atomic orbital-based quantum chemical matrices from a semi-empirical method, spGFN1-xTB. The unified features set is able to represent molecules under different conditions, varying spin, charge, and environmental effects.

The framework consists of two parts. First part is the QM simulation, which we employ spGFN1-xTB method to predict the electronic structure with a low cost. Second part is the machine learning part, which learns how to map the QM-informed features (the quantum chemical matrices) to the target property. For the machine learning part, we employ the UNiTE framework, which allows the model to satisfy SE(3)-equivariance (rotation and translation in 3D) in overall.

Please read through this document to correctly setup the environment and prepare data for orbital learning!


## Environment Setup
Run setup_env.sh to install the necessary packages.
```bash
bash setup_env.sh
```

## Testing
Run the following command to test the environment setup:
```bash
pytest tests
```

## Examples

Follow the examples given in the `/examples` directory to run sample data generation and sample training.

## Installation for Data Generation (Orbital Features)

### 1. Clone `tblite`

`tblite` is a light-weight package for tight-binding methods (GFNn-xTB). We can install `tblite` anywhere, but let's install it outside.

```bash
cd ..
git clone https://github.com/tblite/tblite.git
cd tblite
```

### 2. Install using Meson

Make sure you have `meson`, `ninja`, `gcc`, `gfortran`. Set the following local variables,

```bash
export CC=gcc
export FC=gfortran
```

and install using meson

```bash
meson setup _build --prefix=$HOME/.local -Dpython=true
meson compile -C _build
meson test -C _build --print-errorlogs
meson install -C _build
```

Then setup the library path. E.g.,

```bash
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/path/to/lib
```

Now `tblite` will be ready.

## Citation
If this repository is useful for your research, please consider citing the relevant works:

**QM9star Dataset:**
```bibtex
@article{qm9star,
    author = {Tang, Miao-Jiong and Zhu, Tian-Cheng and Zhang, Shuo-Qing and Hong, Xin},
    title = {{QM9star: A Dataset for Machine Learning in Quantum Chemistry Beyond Equilibrium}},
    journal = {Scientific Data},
    year = {2024},
    url = {https://www.nature.com/articles/s41597-024-03933-6}
}
```

**Geom3D:**
```bibtex
@article{geom3d,
    title={Symmetry-Informed Geometric Representation for Molecules, Proteins, and Crystalline Materials},
    author={Liu, Shengchao and Du, Weitao and Li, Yanjing and Li, Zhuoxinran and Zheng, Zhiling and Duan, Chenru and Ma, Zhiming and Yaghi, Omar and Anandkumar, Anima and Borgs, Christian and others},
    journal={arXiv preprint arXiv:2306.09375},
    year={2023}
}
```

**SpookyNet:**
```bibtex
@article{spookynet,
    author = {Unke, O. T., Chmiela, S., Gastegger, M., Schütt, K. T., Sauceda, H. E., & Müller, K. R.},
    title = {{Spookynet: Learning Force Fields with Electronic Degrees of Freedom and Nonlocal Effects}},
    journal = {Nature Communications},
    volume = {12},
    number = {1},
    pages = {1-14},
    year = {2021}
}
```

**EquiformerV2:**
```bibtex
@inproceedings{equiformer_v2,
    title={{EquiformerV2: Improved Equivariant Transformer for Scaling to Higher-Degree Representations}}, 
    author={Yi-Lun Liao and Brandon Wood and Abhishek Das* and Tess Smidt*},
    booktitle={International Conference on Learning Representations (ICLR)},
    year={2024},
    url={https://openreview.net/forum?id=mCOBKZmrzD}
}
```

**GFN1-xTB, spGFN1-xTB:**
```bibtex
@article{gfn1_xtb,
  title={A robust and accurate tight-binding quantum chemical method for structures, vibrational frequencies, and noncovalent interactions of large molecular systems parametrized for all spd-block elements (Z= 1--86)},
  author={Grimme, Stefan and Bannwarth, Christoph and Shushkov, Philip},
  journal={Journal of chemical theory and computation},
  volume={13},
  number={5},
  pages={1989--2009},
  year={2017},
  publisher={ACS Publications}
}
@article{spgfn1_xtb,
  title={High-throughput screening of spin states for transition metal complexes with spin-polarized extended tight-binding methods},
  author={Neugebauer, Hagen and B{\"a}dorf, Benedikt and Ehlert, Sebastian and Hansen, Andreas and Grimme, Stefan},
  journal={Journal of computational chemistry},
  volume={44},
  number={27},
  pages={2120--2129},
  year={2023},
  publisher={Wiley Online Library}
}
```