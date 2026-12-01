"""Extract NEB energetics, TS geometry metrics and wall times (Fig. 2, SI Figs 6-8).

Inputs (read-only):
  neb_old/neb/<solvent>_pd/             GPU4PySCF reference (wB97M-V/def2-TZVPD/SMD), 8 images,
                                        CI fmax 0.05 (neb_fire_0.05fmax/), BFGS endpoint optimizations (GH200).
                                        Structures/energies used for Fig. 2D-F and SI Figs 6-7.
  neb_real/neb/<solvent>_pd/            the same reference protocol re-run on 1x H200 + 32 cores (neb_tight/,
                                        walltime.json = whole job) for water/methanol/toluene: Fig. 2G timings.
  claisen_apte_orbitall_final/orbitall_<code>/   OrbitAll NEB (neb_fire_tight/) + FIRE endpoint opts
  diels_alder_orbitall_final/orbitall_<code>/    OrbitAll Diels-Alder NEB (neb_fire_10img/)
  neb_figure/neb_figure/ts_*/, da_ts_*/          TS files used to draw the published figures

Outputs (results/extracted/neb/):
  claisen_energetics.csv     E_R, E_TS, E_P (Ha) and barrier / reaction energy (kcal/mol)
  claisen_ts_metrics.csv     r_CO, r_CC (Å) and Kabsch RMSD to Ref. TS (Å)
  claisen_walltimes.csv      per-stage wall time from ASE optimizer logs
  diels_alder_energetics.csv, diels_alder_ts_metrics.csv
  checks.txt                 consistency checks (TS files vs figure copies, TS = band maximum)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from ase.io import Trajectory

import json

from _common import (CLAISEN_CC_BOND, CLAISEN_CO_BOND, CLAISEN_ORB, CLAISEN_SOLVENTS, DA_ORB,
                     DA_CC1_BOND, DA_CC2_BOND, DA_REF, DA_UMA, DA_SOLVENTS, EXTRACTED, H200_ORB_SOLVENTS, H200_REF_SOLVENTS, HARTREE_TO_KCAL, NEB_FIG,
                     NEB_REF, NEB_REF_H200, ORB_H200, bond_length,
                     kabsch_rmsd, parse_ase_optimizer_lines, parse_ase_optimizer_log, read_xyz, read_xyz_frames,
                     split_optimizer_runs, write_csv, xyz_energy_hartree)

OUT = EXTRACTED / "neb"
N_IMAGES_REF = 8
N_IMAGES_ORB_CLAISEN = 8
N_IMAGES_ORB_DA = 10
checks: list[str] = []


def ref_ts_file(ref_dir: Path) -> Path:
    for name in ("ts_tight.xyz", "ts.xyz"):
        if (ref_dir / name).exists():
            return ref_dir / name
    raise FileNotFoundError(ref_dir)


def same_structure(a: Path, b: Path, tol: float = 1e-6) -> bool:
    sa, pa = read_xyz(a)
    sb, pb = read_xyz(b)
    return sa == sb and np.allclose(pa, pb, atol=tol)


def final_band(traj_path: Path, n_images: int):
    """Last (n_images + 2) frames of an ASE NEB trajectory = converged band (same as record_ts.py)."""
    traj = Trajectory(str(traj_path))
    band = [traj[i] for i in range(len(traj) - (n_images + 2), len(traj))]
    energies = []
    for img in band:
        try:
            energies.append(img.get_potential_energy())
        except Exception:
            energies.append(float("nan"))
    return band, np.array(energies)


def check_ts_is_band_max(ts_path: Path, band_traj: Path, n_images: int, label: str) -> None:
    band, energies = final_band(band_traj, n_images)
    imax = int(np.nanargmax(energies))
    _, pos_ts = read_xyz(ts_path)
    ok = np.allclose(band[imax].get_positions(), pos_ts, atol=1e-5)
    checks.append(f"[{'OK' if ok else 'MISMATCH'}] {label}: TS file == highest-energy image "
                  f"(index {imax}/{n_images + 1}) of final CI band")


def neb_force_calls(traj_path: Path, n_images: int) -> int:
    """Number of NEB iterations recorded in an ASE NEB trajectory (all images written per step)."""
    n_frames = len(Trajectory(str(traj_path)))
    return n_frames // (n_images + 2)


# ------------------------------------------------------------------ Claisen
energetics, metrics, walltimes = [], [], []
for solvent, (code, ref_name) in CLAISEN_SOLVENTS.items():
    ref_dir = NEB_REF / ref_name
    orb_dir = CLAISEN_ORB / f"orbitall_{code}"
    fig_dir = NEB_FIG / f"ts_{code}"

    files = {
        "Ref.": {"R": ref_dir / "ase_opt_reactant.xyz", "TS": ref_ts_file(ref_dir),
                 "P": ref_dir / "ase_opt_product.xyz"},
        "OrbitAll": {"R": orb_dir / "ase_opt_reactant.xyz", "TS": orb_dir / "ts.xyz",
                     "P": orb_dir / "ase_opt_product.xyz"},
    }

    # consistency with the TS files used for the figure
    for method, tag in (("Ref.", "ref"), ("OrbitAll", "orbitall")):
        fig_ts = fig_dir / f"claisen_{tag}_{code}_ts_tight.xyz"
        if fig_ts.exists():
            ok = same_structure(files[method]["TS"], fig_ts)
            checks.append(f"[{'OK' if ok else 'MISMATCH'}] Claisen {solvent} {method}: "
                          f"{files[method]['TS'].relative_to(files[method]['TS'].parents[2])} == {fig_ts.name}")
    check_ts_is_band_max(files["Ref."]["TS"], ref_dir / "neb_fire_0.05fmax" / "neb_ci.traj",
                         N_IMAGES_REF, f"Claisen {solvent} Ref.")
    check_ts_is_band_max(files["OrbitAll"]["TS"], orb_dir / "neb_fire_tight" / "neb_ci.traj",
                         N_IMAGES_ORB_CLAISEN, f"Claisen {solvent} OrbitAll")

    _, ref_ts_pos = read_xyz(files["Ref."]["TS"])
    for method, f in files.items():
        eR, eTS, eP = (xyz_energy_hartree(f[k]) for k in ("R", "TS", "P"))
        energetics.append({
            "reaction": "Claisen (APTE)", "solvent": solvent, "method": method,
            "E_reactant_Ha": f"{eR:.10f}", "E_TS_Ha": f"{eTS:.10f}", "E_product_Ha": f"{eP:.10f}",
            "barrier_kcal_mol": f"{(eTS - eR) * HARTREE_TO_KCAL:.4f}",
            "reaction_energy_kcal_mol": f"{(eP - eR) * HARTREE_TO_KCAL:.4f}",
            "in_main_Fig2": solvent in ("water", "methanol", "toluene"),
        })
        _, pos = read_xyz(f["TS"])
        metrics.append({
            "reaction": "Claisen (APTE)", "solvent": solvent, "method": method,
            "r_CO_A": f"{bond_length(pos, *CLAISEN_CO_BOND):.4f}",
            "r_CC_A": f"{bond_length(pos, *CLAISEN_CC_BOND):.4f}",
            "RMSD_vs_Ref_A": f"{kabsch_rmsd(ref_ts_pos, pos):.4f}",
        })

    # --- wall times: Ref. On H200 (neb_real) for the Fig. 2 solvents, otherwise the GH200 runs (SI only)
    if solvent in H200_REF_SOLVENTS:
        h200 = NEB_REF_H200 / ref_name
        run_dir, neb_sub, hw = h200, "neb_tight", "1x NVIDIA H200, 32 CPU cores"
        # the H200 re-run must reproduce the structures/energies plotted in Fig. 2 (taken from neb_old)
        pairs = [(h200 / "ts.xyz", files["Ref."]["TS"]),
                 (h200 / "ase_opt_reactant.xyz", files["Ref."]["R"]),
                 (h200 / "ase_opt_product.xyz", files["Ref."]["P"])]
        dx = max(float(np.abs(read_xyz(a)[1] - read_xyz(b)[1]).max()) for a, b in pairs)
        de = max(abs(xyz_energy_hartree(a) - xyz_energy_hartree(b)) * HARTREE_TO_KCAL for a, b in pairs)
        checks.append(f"[{'OK' if dx < 1e-3 and de < 1e-3 else 'MISMATCH'}] Claisen {solvent} Ref.: H200 re-run "
                      f"(neb_real) reproduces R/TS/P of neb_old: max |dxyz| = {dx:.1e} Å, max |dE| = {de:.1e} kcal/mol")
        wj = json.loads((h200 / neb_sub / "walltime.json").read_text())
        walltimes.append({"reaction": "Claisen (APTE)", "solvent": solvent, "method": "Ref.",
                          "stage": "total_job", "source": f"SLURM job {wj['job_id']} walltime.json ({wj['start_time']} to {wj['end_time']})",
                          "hardware": hw, "optimizer": "", "n_steps": "", "span_s": "",
                          "mean_step_s": "", "span_plus_one_step_s": f"{float(wj['walltime_seconds']):.1f}",
                          "final_energy_eV": "", "final_fmax": ""})
    else:
        run_dir, neb_sub, hw = ref_dir, "neb_fire_0.05fmax", "1x NVIDIA GH200 (Grace-Hopper, 72 CPU cores)"
    ref_stages = {
        "endpoint_opt_reactant": run_dir / "ase_opt_reactant" / "opt.log",
        "endpoint_opt_product": run_dir / "ase_opt_product" / "opt.log",
        "neb_pre_relax": run_dir / neb_sub / "neb_pre_fire.log",
        "neb_climbing_image": run_dir / neb_sub / "neb_ci_fire.log",
    }
    for stage, log in ref_stages.items():
        info = parse_ase_optimizer_log(log)
        walltimes.append({"reaction": "Claisen (APTE)", "solvent": solvent, "method": "Ref.",
                          "stage": stage, "source": "ASE optimizer log timestamps", "hardware": hw,
                          **{k: (f"{v:.1f}" if isinstance(v, float) else v) for k, v in info.items()}})
    # --- wall times: OrbitAll. H200 re-run with job timer + SLURM stdout (neb_example) for the Fig. 2 solvents
    if solvent in H200_ORB_SOLVENTS:
        h200 = ORB_H200 / f"orbitall_{code}"
        hw = "1x NVIDIA H200, 32 CPU cores"
        pairs = [(h200 / "ts.xyz", files["OrbitAll"]["TS"]),
                 (h200 / "reactant_opt.xyz", files["OrbitAll"]["R"]),
                 (h200 / "product_opt.xyz", files["OrbitAll"]["P"])]
        dx = max(float(np.abs(read_xyz(a)[1] - read_xyz(b)[1]).max()) for a, b in pairs)
        de = max(abs(xyz_energy_hartree(a) - xyz_energy_hartree(b)) * HARTREE_TO_KCAL for a, b in pairs)
        checks.append(f"[{'OK' if dx < 1e-3 and de < 1e-3 else 'MISMATCH'}] Claisen {solvent} OrbitAll: H200 re-run "
                      f"(neb_example) reproduces R/TS/P: max |dxyz| = {dx:.1e} Å, max |dE| = {de:.1e} kcal/mol")
        wj = json.loads((h200 / "walltime.json").read_text())
        walltimes.append({"reaction": "Claisen (APTE)", "solvent": solvent, "method": "OrbitAll",
                          "stage": "total_job", "source": f"SLURM job {wj['job_id']} walltime.json ({wj['start_time']} to {wj['end_time']})",
                          "hardware": hw, "optimizer": "", "n_steps": "", "span_s": "",
                          "mean_step_s": "", "span_plus_one_step_s": f"{float(wj['walltime_seconds']):.1f}",
                          "final_energy_eV": "", "final_fmax": ""})
        neb_runs = split_optimizer_runs(next(h200.glob("slurm-*.out")))
        assert len(neb_runs) == 2, f"expected pre-relax + CI blocks in SLURM output for {solvent}"
        stage_src = {"neb_pre_relax": (neb_runs[0], "SLURM stdout timestamps"),
                     "neb_climbing_image": (neb_runs[1], "SLURM stdout timestamps"),
                     "endpoint_opt_reactant": ((h200 / "reactant_opt" / "opt.log").read_text().splitlines(), "ASE optimizer log timestamps"),
                     "endpoint_opt_product": ((h200 / "product_opt" / "opt.log").read_text().splitlines(), "ASE optimizer log timestamps")}
        for stage, (lines, src) in stage_src.items():
            info = parse_ase_optimizer_lines(lines)
            walltimes.append({"reaction": "Claisen (APTE)", "solvent": solvent, "method": "OrbitAll",
                              "stage": stage, "source": src, "hardware": hw,
                              **{k: (f"{v:.1f}" if isinstance(v, float) else v) for k, v in info.items()}})
    else:  # SI-only solvents: endpoint logs only; the NEB stage logs were not written
        for stage, log in {"endpoint_opt_reactant": orb_dir / "ase_opt_run_reactant" / "opt.log",
                           "endpoint_opt_product": orb_dir / "ase_opt_run_product" / "opt.log"}.items():
            info = parse_ase_optimizer_log(log)
            walltimes.append({"reaction": "Claisen (APTE)", "solvent": solvent, "method": "OrbitAll",
                              "stage": stage, "source": "ASE optimizer log timestamps", "hardware": "unknown (no job script)",
                              **{k: (f"{v:.1f}" if isinstance(v, float) else v) for k, v in info.items()}})
        for stage, traj in {"neb_pre_relax": orb_dir / "neb_fire_tight" / "neb_pre.traj",
                            "neb_climbing_image": orb_dir / "neb_fire_tight" / "neb_ci.traj"}.items():
            walltimes.append({"reaction": "Claisen (APTE)", "solvent": solvent, "method": "OrbitAll",
                              "stage": stage, "source": "not recorded (no optimizer log)", "hardware": "unknown (no job script)",
                              "optimizer": "FIRE", "n_steps": neb_force_calls(traj, N_IMAGES_ORB_CLAISEN) - 1,
                              "span_s": "", "mean_step_s": "", "span_plus_one_step_s": "",
                              "final_energy_eV": "", "final_fmax": ""})

write_csv(OUT / "claisen_energetics.csv", energetics)
write_csv(OUT / "claisen_ts_metrics.csv", metrics)
write_csv(OUT / "claisen_walltimes.csv", walltimes)

# UMA vacuum TS (SI only): metrics vs Ref.
uma_vac = NEB_FIG / "ts_vac" / "claisen_uma_vac_ts_tight.xyz"
if uma_vac.exists():
    _, ref_pos = read_xyz(NEB_FIG / "ts_vac" / "claisen_ref_vac_ts_tight.xyz")
    _, pos = read_xyz(uma_vac)
    write_csv(OUT / "claisen_uma_vacuum_ts_metrics.csv", [{
        "reaction": "Claisen (APTE)", "solvent": "vacuum", "method": "UMA-s-1p2 (NEB)",
        "E_TS_Ha": f"{xyz_energy_hartree(uma_vac):.10f}",
        "r_CO_A": f"{bond_length(pos, *CLAISEN_CO_BOND):.4f}",
        "r_CC_A": f"{bond_length(pos, *CLAISEN_CC_BOND):.4f}",
        "RMSD_vs_Ref_A": f"{kabsch_rmsd(ref_pos, pos):.4f}",
        "note": "UMA NEB run folder not provided; only the TS file from neb_figure/ts_vac is available",
    }])

# ------------------------------------------------------------------ Diels-Alder (SI Fig. 8)
da_e, da_m = [], []
for solvent, code in DA_SOLVENTS.items():
    fig_dir = NEB_FIG / f"da_ts_{code}"
    runs = {  # method: (run dir, TS file, NEB band trajectory, figure TS file)
        "Ref.": (DA_REF / f"{solvent}_pd_tight", "ts_10img.xyz", "neb_fire_10img/neb_ci.traj",
                 fig_dir / f"da_ref_{code}_ts_tight.xyz"),
        "OrbitAll": (DA_ORB / f"orbitall_{code}", "ts.xyz", "neb_fire_10img/neb_ci.traj",
                     fig_dir / f"da_orbitall_{code}_ts_tight.xyz"),
    }
    if solvent == "vacuum":
        runs["UMA-s-1p2"] = (DA_UMA / "vacuum_uma", "ts.xyz", "neb_fire_10img/neb_ci.traj",
                             fig_dir / f"da_uma_{code}_ts_tight.xyz")
    ref_pos = read_xyz(runs["Ref."][0] / runs["Ref."][1])[1]
    for method, (d, ts_name, band, fig_ts) in runs.items():
        ts = d / ts_name
        eR = xyz_energy_hartree(d / "ase_opt_cp.xyz") + xyz_energy_hartree(d / "ase_opt_mvk.xyz")
        eTS, eP = xyz_energy_hartree(ts), xyz_energy_hartree(d / "ase_opt_product.xyz")
        da_e.append({"reaction": "Diels-Alder (CP+MVK)", "solvent": solvent, "method": method,
                     "E_reactants_separated_Ha": f"{eR:.10f}", "E_TS_Ha": f"{eTS:.10f}", "E_product_Ha": f"{eP:.10f}",
                     "barrier_kcal_mol": f"{(eTS - eR) * HARTREE_TO_KCAL:.4f}",
                     "reaction_energy_kcal_mol": f"{(eP - eR) * HARTREE_TO_KCAL:.4f}"})
        check_ts_is_band_max(ts, d / band, N_IMAGES_ORB_DA, f"Diels-Alder {solvent} {method}")
        if fig_ts.exists():
            checks.append(f"[{'OK' if same_structure(ts, fig_ts) else 'MISMATCH'}] Diels-Alder {solvent} {method}: "
                          f"{ts.parent.name}/{ts.name} == {fig_ts.name}")
        pos = read_xyz(ts)[1]
        da_m.append({"reaction": "Diels-Alder (CP+MVK)", "solvent": solvent, "method": method,
                     "r_CC1_A": f"{bond_length(pos, *DA_CC1_BOND):.4f}",
                     "r_CC2_A": f"{bond_length(pos, *DA_CC2_BOND):.4f}",
                     "RMSD_vs_Ref_A": f"{kabsch_rmsd(ref_pos, pos):.4f}"})
write_csv(OUT / "diels_alder_energetics.csv", da_e)
write_csv(OUT / "diels_alder_ts_metrics.csv", da_m)

(OUT / "checks.txt").write_text("\n".join(checks) + "\n")
print("\n".join(checks))
print(f"wrote {OUT}")
