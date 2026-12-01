"""Extract the small per-molecule tables the figures need from the large HDF5 files.

Reads (read-only, via pyfive — pure-Python HDF5 reader):
  ../polypeptide.hdf5                       151 polypeptide geometries (B3LYP-optimized) + labels/timings
  ../qm9star_{neutral,anion,cation,radical}_small.hdf5   QM9star splits (train/val/test)
  ../qm9star_rand_500xyzs.hdf5              500 random QM9star molecules used for timing (Fig. 4B)

Writes (results/extracted/metadata/):
  polypeptide_metadata.csv      id, charge, net_spin, n_atoms, n_heavy, energies (Ha), timings (s)
  qm9star_test_nheavy.csv       id (= <molecule>_<geometry>, as in results CSVs), category, n_heavy
  qm9star_splits.csv            id, category, split  (train / val / test membership)
  qm9star_timing500_metadata.csv  id, n_atoms, B3LYP and xTB single-point times (s)
"""
from __future__ import annotations

import time

import numpy as np
import pyfive

from _common import EXTRACTED, ROOT, write_csv

OUT = EXTRACTED / "metadata"
CATEGORIES = ["neutral", "anion", "cation", "radical"]


def scalar(ds):
    return np.asarray(ds[()]).item()


# ---------------------------------------------------------------- polypeptides
t0 = time.time()
f = pyfive.File(str(ROOT / "polypeptide.hdf5"))
rows = []
for mol in f["test"].keys():
    for geo in f["test"][mol].keys():
        g = f["test"][mol][geo]
        z = np.asarray(g["atomic_numbers"][()])
        rows.append({
            "id": f"{mol}_{geo}",
            "molecule": mol,
            "charge": int(scalar(g["charge"])),
            "net_spin": int(scalar(g["net_spin"])),
            "n_atoms": len(z),
            "n_heavy": int((z > 1).sum()),
            "E_B3LYP-D3(BJ)_6-311+G(d,p)_Ha": f'{scalar(g["E_b3lyp-d3bj2b_6-311+G(d,p)_Ha"]):.10f}',
            "E_GFN1-xTB_Ha": f'{scalar(g["XTB1_energy_Ha"]):.10f}',
            "time_B3LYP_singlepoint_s": f'{scalar(g["b3lyp-d3bj2b_singlepoint_time_s"]):.3f}',
            "time_xTB_singlepoint_s": f'{scalar(g["XTB1_singlepoint_time_s"]):.4f}',
            "time_singlepoint_s": f'{scalar(g["singlepoint_time_s"]):.4f}',
        })
write_csv(OUT / "polypeptide_metadata.csv", rows)
print(f"polypeptides: {len(rows)} geometries from {len(f['test'].keys())} molecules ({time.time() - t0:.1f}s)")

# ---------------------------------------------------------------- QM9star splits + test heavy-atom counts
nheavy_rows, split_rows = [], []
for ctgr in CATEGORIES:
    t0 = time.time()
    f = pyfive.File(str(ROOT / f"qm9star_{ctgr}_small.hdf5"))
    for split in f.keys():
        grp = f[split]
        for mol in grp.keys():
            for geo in grp[mol].keys():
                mid = f"{mol}_{geo}"
                split_rows.append({"id": mid, "category": ctgr, "split": split})
                if split == "test":
                    z = np.asarray(grp[mol][geo]["atomic_numbers"][()])
                    nheavy_rows.append({"id": mid, "category": ctgr, "n_atoms": len(z),
                                        "n_heavy": int((z > 1).sum())})
    print(f"qm9star {ctgr}: done ({time.time() - t0:.1f}s)")
write_csv(OUT / "qm9star_test_nheavy.csv", nheavy_rows)
write_csv(OUT / "qm9star_splits.csv", split_rows)
counts = {}
for r in split_rows:
    counts[(r["category"], r["split"])] = counts.get((r["category"], r["split"]), 0) + 1
print("split sizes:", counts)

# ---------------------------------------------------------------- QM9star timing subset (Fig. 4B)
f = pyfive.File(str(ROOT / "qm9star_rand_500xyzs.hdf5"))
rows = []
for mol in f["test"].keys():
    for geo in f["test"][mol].keys():
        g = f["test"][mol][geo]
        z = np.asarray(g["atomic_numbers"][()])
        rows.append({
            "id": f"{mol}_{geo}", "charge": int(scalar(g["charge"])), "net_spin": int(scalar(g["net_spin"])),
            "n_atoms": len(z), "n_heavy": int((z > 1).sum()),
            "time_B3LYP_singlepoint_s": f'{scalar(g["b3lyp-d3bj2b_singlepoint_time_s"]):.3f}',
            "time_xTB_singlepoint_s": f'{scalar(g["XTB1_singlepoint_time_s"]):.4f}',
        })
write_csv(OUT / "qm9star_timing500_metadata.csv", rows)
print(f"timing subset: {len(rows)}")
