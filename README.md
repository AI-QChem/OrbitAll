# OrbitAll: A Unified Quantum Chemical Representation Deep Learning Framework for All Molecular Systems


![OrbitAll Framework](figs/OrbitAll.png)

OrbitAll is a orbital learning framework that learns the unified representation for all molecular systems. The representation is a set of atomic orbital-based quantum chemical matrices from a semi-empirical method, spGFN1-xTB. The unified features set is able to represent molecules under different conditions, varying spin, charge, and environmental effects.

The framework consists of two parts. First part is the QM simulation, which we employ spGFN1-xTB method to predict the electronic structure with a low cost. Second part is the machine learning part, which learns how to map the QM-informed features (the quantum chemical matrices) to the target property. For the machine learning part, we employ the UNiTE framework, which allows the model to satisfy SE(3)-equivariance (rotation and translation in 3D) in overall.

Please read through this document to correctly setup the environment and prepare data for orbital learning!

## Installation
To install the OrbitAll framework, follow these steps:

1. Clone the repository:
```bash
git clone https://github.com/AI-QChem/OrbitAll.git
cd OrbitAll
```

2. Initialize submodules:
```bash
git submodule update --init --recursive
```

3. Install the required packages:
```bash
bash setup_env.sh
```

4. Testing the installation:
```bash
pytest tests
```

5. Change the LD_LIBRARY_PATH to include the tblite library: 
This is necessary each time you start a new terminal.
```bash
export LD_LIBRARY_PATH=models/tblite/_build/:$LD_LIBRARY_PATH     
```

## Examples

Follow the examples given in the `/examples` directory to run sample data generation and sample training.

## Citation
If this repository is useful for your research, please consider citing the relevant works:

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
