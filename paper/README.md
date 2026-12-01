# Scripts behind the paper's results

The data referred to below is in the Zenodo record (TODO DOI).

## `reaction_paths/` (Fig. 2D-F, Supplementary Figs 6-8)

| Script | Purpose |
|---|---|
| `run_claisen_orbitall.sh` | OrbitAll NEB and endpoint optimizations for the Claisen rearrangement of allyl p-tolyl ether (8 solvents). |
| `run_claisen_reference.sh` | Reference NEB at ωB97M-V/def2-TZVPD (SMD) with GPU4PySCF 1.7.0. |
| `run_diels_alder_orbitall.sh` | OrbitAll NEB for the cyclopentadiene + methyl vinyl ketone Diels-Alder reaction. |
| `run_diels_alder_reference.sh` | Reference NEB for the Diels-Alder reaction at ωB97M-V/def2-TZVPD (SMD) with GPU4PySCF. |
| `run_diels_alder_uma.sh`, `uma_neb.py`, `uma_ase_opt.py` | UMA-s-1p2 NEB for the Diels-Alder reaction in vacuum. |
| `orbitall_neb.py`, `orbitall_ase_opt.py` | ASE drivers that use `orbitall.interface.ase.OrbitAllCalculator` (g-xTB features, GBE solvation). |
| `gpu4pyscf_neb.py`, `gpu4pyscf_ase_opt.py` | The same drivers with a GPU4PySCF DFT calculator. |
| `neb_workflow.py`, `ase_opt_workflow.py`, `record_ts.py` | Shared NEB and optimization pipeline (ASE 3.27.0), and TS extraction (highest-energy image of the converged band). |
| `structures/` | Starting structures (NEB endpoints and endpoint guesses). |

The barrier is E(TS) − E(reactant) and the reaction energy is E(product) − E(reactant). The reactant and
product energies come from the separately optimized endpoints.

## `umbrella_sampling/` (Fig. 2G, Supplementary Figs 9-10)

`uma_umbrella.py window` runs one umbrella window with UMA-s-1p2 and PLUMED, and `uma_umbrella.py wham` runs
the 1D WHAM analysis. `run_umbrella_windows.sh` runs the 31 windows of one solvent followed by WHAM.

## `analysis/` (Source Data and the Zenodo package)

| Script | Output |
|---|---|
| `01_extract_neb.py` | Energies, barriers, TS bond lengths, RMSDs and wall times from the NEB runs. |
| `02_extract_uma.py` | Umbrella-sampling wall times and WHAM potentials of mean force. |
| `03_extract_hdf5_metadata.py` | Per-molecule metadata (heavy-atom counts, timings, splits) from the HDF5 datasets. |
| `04_build_source_data.py` | `Source_Data_Fig2.xlsx` to `Source_Data_Fig6.xlsx`. |
| `05_stage_zenodo.py` | The Zenodo data package. |
| `strip_checkpoints.py` | Removes optimizer and trainer state from checkpoints before release. |

These scripts read the raw run outputs in the folder layout described at the top of `_common.py`.
