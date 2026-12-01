"""Stage the Zenodo data deposit: only the information needed to interpret, verify and extend the paper.

Everything is COPIED from the original folders (originals untouched). Many small files are bundled
into a few zip archives (a Zenodo record allows at most 100 files).

Output: results/zenodo/
    staging/<dataset>/...          unpacked tree (for inspection)
    upload/                        exactly what to upload to Zenodo
        README.md
        reaction_paths.zip         Claisen + Diels-Alder: optimized R/TS/P, converged NEB bands, summary CSVs
        umbrella_sampling_uma.zip  UMA umbrella sampling: initial (PACKMOL) and final configs, COLVAR, metadata, PMFs
        polypeptides.zip           151 B3LYP-optimized polypeptide geometries + labels
        qm9star_splits.zip         QM9star train/val/test membership (IDs only; QM9star itself is third-party)
        t1x_solv.h5                T1x-Solv dataset (already minimal: geometry, Z, Q, S, solvent, wB97M-V E/F)
        checkpoints_*.zip          pretrained OrbitAll models (stripped checkpoint if available, else original)
"""
from __future__ import annotations

import json
import re
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pyfive
from ase.data import chemical_symbols
from ase.io import Trajectory

from _common import (BOHR_TO_ANG, CLAISEN_ORB, CLAISEN_SOLVENTS, DA_ORB, DA_REF, DA_SOLVENTS, DA_UMA, EXTRACTED,
                     HARTREE_TO_EV,
                     NEB_FIG, NEB_REF, ROOT, UMA, ZENODO, read_xyz, write_xyz, xyz_energy_hartree)

STAGE = ZENODO / "staging"
UPLOAD = ZENODO / "upload"
for d in (STAGE, UPLOAD):
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)


def copy_xyz(src: Path, dst: Path, comment: str) -> None:
    sym, pos = read_xyz(src)
    e = xyz_energy_hartree(src)
    write_xyz(dst, sym, pos, f'{comment} energy_hartree={e:.10f} energy_eV={e * HARTREE_TO_EV:.8f}')


def write_band(traj: Path, n_images: int, dst: Path, comment: str) -> None:
    t = Trajectory(str(traj))
    frames = [t[i] for i in range(len(t) - (n_images + 2), len(t))]
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "w", newline="\n") as f:
        for k, a in enumerate(frames):
            try:
                e = a.get_potential_energy()
                etxt = f"energy_eV={e:.8f} energy_hartree={e / HARTREE_TO_EV:.10f}"
            except Exception:
                etxt = "energy_eV=nan"
            pos = a.get_positions()
            f.write(f"{len(a)}\n{comment} image={k}/{n_images + 1} {etxt}\n")
            for s, p in zip(a.get_chemical_symbols(), pos):
                f.write(f"{s:<2s} {p[0]:16.8f} {p[1]:16.8f} {p[2]:16.8f}\n")


def zip_dir(src: Path, dst: Path) -> None:
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(src.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(src.parent))
    print(f"  {dst.name}: {dst.stat().st_size / 1e6:.1f} MB")


# ------------------------------------------------------------------ 1. reaction paths
rp = STAGE / "reaction_paths"
for solvent, (code, ref_name) in CLAISEN_SOLVENTS.items():
    ref, orb = NEB_REF / ref_name, CLAISEN_ORB / f"orbitall_{code}"
    base = rp / "claisen_allyl_p-tolyl_ether" / solvent
    ref_ts = ref / ("ts_tight.xyz" if (ref / "ts_tight.xyz").exists() else "ts.xyz")
    lvl = f"method=wB97M-V/def2-TZVPD/SMD({solvent})" if solvent != "vacuum" else "method=wB97M-V/def2-TZVPD"
    copy_xyz(ref / "ase_opt_reactant.xyz", base / "reference_wB97M-V" / "reactant.xyz", lvl)
    copy_xyz(ref_ts, base / "reference_wB97M-V" / "ts.xyz", lvl)
    copy_xyz(ref / "ase_opt_product.xyz", base / "reference_wB97M-V" / "product.xyz", lvl)
    write_band(ref / "neb_fire_0.05fmax" / "neb_ci.traj", 8, base / "reference_wB97M-V" / "neb_band.xyz", lvl)
    lvl = f"method=OrbitAll-T1xSolv solvent={solvent}"
    copy_xyz(orb / "ase_opt_reactant.xyz", base / "orbitall" / "reactant.xyz", lvl)
    copy_xyz(orb / "ts.xyz", base / "orbitall" / "ts.xyz", lvl)
    copy_xyz(orb / "ase_opt_product.xyz", base / "orbitall" / "product.xyz", lvl)
    write_band(orb / "neb_fire_tight" / "neb_ci.traj", 8, base / "orbitall" / "neb_band.xyz", lvl)
# THF reference only (no OrbitAll run)
thf = NEB_REF / "thf_pd"
if thf.exists():
    base = rp / "claisen_allyl_p-tolyl_ether" / "thf" / "reference_wB97M-V"
    lvl = "method=wB97M-V/def2-TZVPD/SMD(thf)"
    copy_xyz(thf / "ase_opt_reactant.xyz", base / "reactant.xyz", lvl)
    copy_xyz(thf / "ts.xyz", base / "ts.xyz", lvl)
    copy_xyz(thf / "ase_opt_product.xyz", base / "product.xyz", lvl)
    write_band(thf / "neb_fire_0.05fmax" / "neb_ci.traj", 8, base / "neb_band.xyz", lvl)
uma_ts = NEB_FIG / "ts_vac" / "claisen_uma_vac_ts_tight.xyz"
copy_xyz(uma_ts, rp / "claisen_allyl_p-tolyl_ether" / "vacuum" / "uma-s-1p2" / "ts.xyz", "method=UMA-s-1p2")

for solvent, code in DA_SOLVENTS.items():
    d = DA_ORB / f"orbitall_{code}"
    base = rp / "diels_alder_cyclopentadiene_methyl_vinyl_ketone" / solvent
    lvl = f"method=OrbitAll-T1xSolv solvent={solvent}"
    copy_xyz(d / "ase_opt_cp.xyz", base / "orbitall" / "reactant_cyclopentadiene.xyz", lvl)
    copy_xyz(d / "ase_opt_mvk.xyz", base / "orbitall" / "reactant_methyl_vinyl_ketone.xyz", lvl)
    copy_xyz(d / "ts.xyz", base / "orbitall" / "ts.xyz", lvl)
    copy_xyz(d / "ase_opt_product.xyz", base / "orbitall" / "product.xyz", lvl)
    write_band(d / "neb_fire_10img" / "neb_ci.traj", 10, base / "orbitall" / "neb_band.xyz", lvl)
    others = {"reference_wB97M-V": (DA_REF / f"{solvent}_pd_tight", "ts_10img.xyz",
                                    f"method=wB97M-V/def2-TZVPD/SMD({solvent})" if solvent != "vacuum" else "method=wB97M-V/def2-TZVPD")}
    if solvent == "vacuum":
        others["uma-s-1p2"] = (DA_UMA / "vacuum_uma", "ts.xyz", "method=UMA-s-1p2(omol)")
    for sub, (rd, ts_name, lvl) in others.items():
        copy_xyz(rd / "ase_opt_cp.xyz", base / sub / "reactant_cyclopentadiene.xyz", lvl)
        copy_xyz(rd / "ase_opt_mvk.xyz", base / sub / "reactant_methyl_vinyl_ketone.xyz", lvl)
        copy_xyz(rd / ts_name, base / sub / "ts.xyz", lvl)
        copy_xyz(rd / "ase_opt_product.xyz", base / sub / "product.xyz", lvl)
        write_band(rd / "neb_fire_10img" / "neb_ci.traj", 10, base / sub / "neb_band.xyz", lvl)
for name in ["claisen_energetics.csv", "claisen_ts_metrics.csv", "claisen_walltimes.csv",
             "diels_alder_energetics.csv", "diels_alder_ts_metrics.csv"]:
    shutil.copy2(EXTRACTED / "neb" / name, rp / name)

# ------------------------------------------------------------------ 2. UMA umbrella sampling
us = STAGE / "umbrella_sampling_uma"
PATH_RE = re.compile(r"(/[^\s\"']*/)?claisen_uma_umbrella/")


def sanitize(obj):
    if isinstance(obj, dict):
        return {k: sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize(v) for v in obj]
    if isinstance(obj, str):
        return PATH_RE.sub("", obj)
    return obj


for f in sorted((UMA / "solvated").glob("*.extxyz")):
    solvent = f.name.split("_")[1]
    kind = {"r": "reactant", "ts": "ts", "p": "product"}[f.name.split("_")[3]]
    dst = us / solvent / "initial_configurations" / f"{kind}_solvated.extxyz"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(f, dst)
for solvent in ("water", "methanol", "toluene"):
    for w in sorted((UMA / solvent).iterdir()):
        dst = us / solvent / "windows" / w.name
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(w / "final.extxyz", dst / "final.extxyz")
        shutil.copy2(w / "COLVAR", dst / "COLVAR")
        for js in ("metadata.json", "walltime.json"):
            (dst / js).write_text(json.dumps(sanitize(json.loads((w / js).read_text())), indent=2))
    shutil.copy2(EXTRACTED / "uma" / f"pmf_{solvent}.csv", us / solvent / "pmf_wham.csv")
for name in ["uma_windows.csv", "uma_walltime_totals.csv", "pmf_summary.csv"]:
    shutil.copy2(EXTRACTED / "uma" / name, us / name)
shutil.copy2(UMA / "uma_umbrella.py", us / "uma_umbrella.py")

# ------------------------------------------------------------------ 3. polypeptides
pp = STAGE / "polypeptides"
pp.mkdir(parents=True)
f = pyfive.File(str(ROOT / "polypeptide.hdf5"))
with open(pp / "polypeptides_b3lyp_optimized.extxyz", "w", newline="\n") as out:
    for mol in f["test"].keys():
        for geo in f["test"][mol].keys():
            g = f["test"][mol][geo]
            z = np.asarray(g["atomic_numbers"][()])
            pos = np.asarray(g["geometry_bohr"][()]) * BOHR_TO_ANG
            q = int(np.asarray(g["charge"][()]).item())
            s = int(np.asarray(g["net_spin"][()]).item())
            e = float(np.asarray(g["E_b3lyp-d3bj2b_6-311+G(d,p)_Ha"][()]).item())
            out.write(f"{len(z)}\n")
            out.write(f'Properties=species:S:1:pos:R:3 id={mol}_{geo} charge={q} net_spin={s} '
                      f'energy_B3LYP-D3BJ_6-311+G(d,p)_hartree={e:.10f} pbc="F F F"\n')
            for zz, p in zip(z, pos):
                out.write(f"{chemical_symbols[int(zz)]:<2s} {p[0]:16.8f} {p[1]:16.8f} {p[2]:16.8f}\n")
shutil.copy2(EXTRACTED / "metadata" / "polypeptide_metadata.csv", pp / "polypeptide_labels_and_timings.csv")

# ------------------------------------------------------------------ 4. QM9star splits
qs = STAGE / "qm9star_splits"
qs.mkdir(parents=True)
shutil.copy2(EXTRACTED / "metadata" / "qm9star_splits.csv", qs / "qm9star_splits_400K.csv")
shutil.copy2(EXTRACTED / "metadata" / "qm9star_timing500_metadata.csv", qs / "qm9star_timing_subset_500.csv")

# ------------------------------------------------------------------ zip + large files
print("upload/:")
for d in ["reaction_paths", "umbrella_sampling_uma", "polypeptides", "qm9star_splits"]:
    zip_dir(STAGE / d, UPLOAD / f"{d}.zip")
shutil.copy2(ROOT / "orbitall" / "data" / "solv_t1x.h5", UPLOAD / "t1x_solv.h5")
print(f"  t1x_solv.h5: {(UPLOAD / 't1x_solv.h5').stat().st_size / 1e6:.1f} MB")

ck_src = ROOT / "orbitall" / "checkpoints"
stripped = ZENODO / "stripped_checkpoints"            # produced by strip_checkpoints.py on a machine with torch
for name in ["orbitall_omol25_delta", "orbitall_t1xsolv_delta"]:
    d = STAGE / "checkpoints" / name
    d.mkdir(parents=True)
    src_dir = stripped / name if (stripped / name / "best_model.pth").exists() else ck_src / name
    for p in (ck_src / name).iterdir():
        shutil.copy2(src_dir / p.name if (src_dir / p.name).exists() else p, d / p.name)
    print(f"  checkpoint {name}: from {'STRIPPED' if src_dir == stripped / name else 'ORIGINAL (not yet stripped)'}")
    zip_dir(d, UPLOAD / f"checkpoints_{name}.zip")
example = ZENODO / "stripped_example" / "qm9star_10K_1K_2K.hdf5"   # from strip_example_dataset.py (needs h5py)
trimmed = example.exists()
if not trimmed:
    example = ROOT / "orbitall" / "OrbitAll-dev" / "examples" / "02_train_orbitall_model" / "qm9star_10K_1K_2K.hdf5"
shutil.copy2(example, UPLOAD / "qm9star_10K_1K_2K.hdf5")
print(f"  qm9star_10K_1K_2K.hdf5: {(UPLOAD / 'qm9star_10K_1K_2K.hdf5').stat().st_size / 1e6:.1f} MB "
      f"({'TRIMMED' if trimmed else 'ORIGINAL (not yet trimmed)'})")
shutil.copy2(ZENODO / "README.md", UPLOAD / "README.md")
