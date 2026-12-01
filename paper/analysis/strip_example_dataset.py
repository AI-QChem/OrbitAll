"""Write a trimmed copy of the training-example dataset (run on a machine with h5py).

examples/02_train_orbitall_model reads only: atomic_numbers, geometry_bohr, charge, net_spin, the label
B3LYP_Etot_Ha, the delta-learning baseline XTB1_energy_Ha, and the 2body/{F_a,F_b,P_a,P_b,S,H} matrices.
All other fields (MO coefficients 'mo', dipoles, polarizabilities, forces, other properties; about 27% of
the file) are dropped. The original file is not modified.

Usage (from results/scripts/):  python strip_example_dataset.py
Then re-run 05_stage_zenodo.py; it uploads the trimmed copy automatically.
"""
from pathlib import Path

import h5py

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "orbitall" / "OrbitAll-dev" / "examples" / "02_train_orbitall_model" / "qm9star_10K_1K_2K.hdf5"
DST = ROOT / "results" / "zenodo" / "stripped_example" / "qm9star_10K_1K_2K.hdf5"
KEEP = ["atomic_numbers", "geometry_bohr", "charge", "net_spin", "B3LYP_Etot_Ha", "XTB1_energy_Ha", "2body"]

DST.parent.mkdir(parents=True, exist_ok=True)
with h5py.File(SRC, "r") as fin, h5py.File(DST, "w") as fout:
    for split in fin:                                   # train / val / test
        for mol in fin[split]:
            for geo in fin[split][mol]:
                src = fin[split][mol][geo]
                dst = fout.require_group(f"{split}/{mol}/{geo}")
                for key in KEEP:
                    fin.copy(src[key], dst, name=key)
    n = {split: len(fout[split]) for split in fout}
print(f"{SRC.stat().st_size / 1e9:.2f} GB -> {DST.stat().st_size / 1e9:.2f} GB; molecules per split: {n}")
