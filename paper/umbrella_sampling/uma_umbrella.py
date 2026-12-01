#!/usr/bin/env python3
"""
ASE + PLUMED + UMA umbrella sampling.

This is the production-style version. It uses ASE's Plumed calculator to add a
harmonic RESTRAINT bias to UMA forces.

Reaction coordinate:
    xi = r_forming - r_breaking

For Claisen:
    r_forming = forming C-C bond
    r_breaking = breaking C-O bond

Atom indexing:
    - command-line atom indices are ASE/Python 0-based
    - this script converts them to PLUMED 1-based indices internally

Subcommands:
    window : run one biased NVT umbrella window
    wham   : simple 1D WHAM analysis from PLUMED COLVAR files
             (useful for pilot; for final publication you may prefer pymbar,
              Grossfield WHAM, or PLUMED post-processing tools)
"""

import argparse
import csv
import glob
import json
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ase import units
from ase.io import read, write, Trajectory
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import (
    MaxwellBoltzmannDistribution,
    Stationary,
    ZeroRotation,
)
from ase.optimize import FIRE

try:
    from ase.calculators.plumed import Plumed
except Exception as exc:
    raise ImportError(
        "Could not import ASE Plumed calculator. Install py-plumed, e.g.\n"
        "  conda install -c conda-forge py-plumed\n"
        "and make sure ASE can import ase.calculators.plumed.Plumed."
    ) from exc

from fairchem.core import pretrained_mlip, FAIRChemCalculator


K_B_EV_PER_K = 8.617333262145e-5
EV_TO_KCAL_MOL = 23.060547830619


def make_uma_calculator(model_name: str, device: str, seed: int | None = None):
    if seed is None:
        predictor = pretrained_mlip.get_predict_unit(model_name, device=device)
    else:
        predictor = pretrained_mlip.get_predict_unit(model_name, device=device, seed=seed)
    return FAIRChemCalculator(predictor, task_name="omol")


def pair_to_plumed(pair0):
    """Convert 0-based ASE atom indices to 1-based PLUMED atom indices."""
    return int(pair0[0]) + 1, int(pair0[1]) + 1


def ase_units_line():
    """
    ASE documentation recommends setting PLUMED units so they match ASE.
    This makes lengths Angstrom and energies eV for input/output.
    """
    return f"UNITS LENGTH=A TIME={1/(1000 * units.fs)} ENERGY={units.mol/units.kJ}"


def build_plumed_input(
    forming_pair_0based,
    breaking_pair_0based,
    center_A,
    k_eVA2,
    colvar_path,
    stride,
):
    fa, fb = pair_to_plumed(forming_pair_0based)
    ba, bb = pair_to_plumed(breaking_pair_0based)

    lines = [
        ase_units_line(),
        f"dform: DISTANCE ATOMS={fa},{fb}",
        f"dbreak: DISTANCE ATOMS={ba},{bb}",
        "xi: COMBINE ARG=dform,dbreak COEFFICIENTS=1,-1 PERIODIC=NO",
        f"umb: RESTRAINT ARG=xi AT={center_A:.10f} KAPPA={k_eVA2:.10f}",
        f"PRINT ARG=dform,dbreak,xi,umb.bias STRIDE={stride} FILE={colvar_path}",
    ]
    return lines


def get_xi(atoms, forming_pair, breaking_pair, mic=True):
    rf = atoms.get_distance(forming_pair[0], forming_pair[1], mic=mic)
    rb = atoms.get_distance(breaking_pair[0], breaking_pair[1], mic=mic)
    return float(rf - rb), float(rf), float(rb)


def run_window(args):
    outdir = Path(args.out).resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    run_start_wall = time.time()
    run_start_utc = datetime.now(timezone.utc).isoformat()

    forming_pair = (int(args.forming[0]), int(args.forming[1]))
    breaking_pair = (int(args.breaking[0]), int(args.breaking[1]))

    atoms = read(args.xyz)
    atoms.info.update({"charge": args.charge, "spin": args.spin})

    if args.cell is not None:
        atoms.set_cell([args.cell, args.cell, args.cell])
        atoms.set_pbc([True, True, True])
        atoms.wrap()

    xi0, rf0, rb0 = get_xi(atoms, forming_pair, breaking_pair, mic=not args.no_mic)
    print(f"[window] input = {args.xyz}")
    print(f"[window] initial xi = {xi0:.6f} A")
    print(f"[window] initial r_form = {rf0:.6f} A")
    print(f"[window] initial r_break = {rb0:.6f} A")
    print(f"[window] center = {args.center:.6f} A")
    print(f"[window] kappa = {args.k:.6f} eV/A^2")

    base_calc = make_uma_calculator(args.model, args.device, args.seed)

    colvar_path = outdir / "COLVAR"
    plumed_lines = build_plumed_input(
        forming_pair_0based=forming_pair,
        breaking_pair_0based=breaking_pair,
        center_A=args.center,
        k_eVA2=args.k,
        colvar_path=str(colvar_path),
        stride=args.colvar_stride,
    )

    (outdir / "plumed_input.dat").write_text("\n".join(plumed_lines) + "\n")

    metadata = {
        "input_xyz": args.xyz,
        "model": args.model,
        "charge": args.charge,
        "spin_multiplicity": args.spin,
        "forming_pair_0based": list(forming_pair),
        "breaking_pair_0based": list(breaking_pair),
        "forming_pair_plumed_1based": list(pair_to_plumed(forming_pair)),
        "breaking_pair_plumed_1based": list(pair_to_plumed(breaking_pair)),
        "center_A": args.center,
        "k_eVA2": args.k,
        "temperature_K": args.temperature,
        "timestep_fs": args.timestep_fs,
        "eq_steps": args.eq_steps,
        "prod_steps": args.prod_steps,
        "colvar_stride": args.colvar_stride,
        "traj_interval": args.traj_interval,
        "plumed_input": plumed_lines,
    }
    (outdir / "metadata.json").write_text(json.dumps(metadata, indent=2))

    atoms.calc = Plumed(
        calc=base_calc,
        input=plumed_lines,
        timestep=args.timestep_fs * units.fs,
        atoms=atoms,
        kT=units.kB * args.temperature,
        log=str(outdir / "plumed.log"),
        restart=False,
    )

    # Optional biased minimization. Default is off because umbrella sampling
    # is normally an MD method, but it can help remove bad contacts.
    min_wall = 0.0
    if args.min_steps > 0:
        print(f"[window] biased FIRE minimization: {args.min_steps} steps, fmax={args.min_fmax}")
        min_start_wall = time.time()
        opt = FIRE(
            atoms,
            trajectory=str(outdir / "min.traj"),
            logfile=str(outdir / "min.log"),
        )
        opt.run(fmax=args.min_fmax, steps=args.min_steps)
        min_wall = time.time() - min_start_wall

    MaxwellBoltzmannDistribution(atoms, temperature_K=args.temperature)
    Stationary(atoms)
    ZeroRotation(atoms)

    # Do not use ASE's built-in MDLogger here. Some ASE+PLUMED versions
    # return the biased potential energy as a NumPy array, which can break
    # MDLogger's old-style string formatting. We use a small custom logger
    # below that explicitly casts values to Python floats.
    dyn = Langevin(
        atoms,
        timestep=args.timestep_fs * units.fs,
        temperature_K=args.temperature,
        friction=args.friction_per_fs / units.fs,
        logfile=None,
        loginterval=args.log_interval,
    )

    log_path = outdir / "md.log"

    def _as_scalar(x):
        arr = np.asarray(x)
        if arr.size == 1:
            return float(arr.reshape(-1)[0])
        return float(arr.reshape(-1)[0])

    def write_md_log_header():
        with open(log_path, "w") as f:
            f.write("# step time_ps Epot_eV Ekin_eV T_K xi_A r_form_A r_break_A\n")

    md_step_counter = {"n": 0}

    def custom_md_log():
        step = md_step_counter["n"]
        time_ps = step * args.timestep_fs / 1000.0
        try:
            epot = _as_scalar(atoms.get_potential_energy())
        except Exception:
            epot = float("nan")
        try:
            ekin = _as_scalar(atoms.get_kinetic_energy())
        except Exception:
            ekin = float("nan")
        try:
            temp = _as_scalar(atoms.get_temperature())
        except Exception:
            temp = float("nan")
        try:
            xi, r_form, r_break = get_xi(atoms, forming_pair, breaking_pair, mic=not args.no_mic)
        except Exception:
            xi, r_form, r_break = float("nan"), float("nan"), float("nan")
        with open(log_path, "a") as f:
            f.write(
                f"{step:d} {time_ps:.8f} {epot:.12f} {ekin:.12f} "
                f"{temp:.6f} {xi:.10f} {r_form:.10f} {r_break:.10f}\n"
            )

    def increment_log_counter():
        md_step_counter["n"] += args.log_interval
        custom_md_log()

    write_md_log_header()
    dyn.attach(increment_log_counter, interval=args.log_interval)

    print(f"[window] equilibration: {args.eq_steps} steps")
    eq_start_wall = time.time()
    dyn.run(args.eq_steps)
    eq_wall = time.time() - eq_start_wall

    traj = Trajectory(str(outdir / "prod.traj"), "w", atoms)
    dyn.attach(traj.write, interval=args.traj_interval)

    t0 = time.time()
    print(f"[window] production: {args.prod_steps} steps")
    dyn.run(args.prod_steps)
    traj.close()

    write(outdir / "final.extxyz", atoms)

    prod_wall = time.time() - t0
    run_end_wall = time.time()
    run_end_utc = datetime.now(timezone.utc).isoformat()
    total_wall = run_end_wall - run_start_wall

    eq_ps = args.eq_steps * args.timestep_fs / 1000.0
    prod_ps = args.prod_steps * args.timestep_fs / 1000.0
    total_md_ps = eq_ps + prod_ps

    walltime = {
        "schema_version": 1,
        "command": "window",
        "input_xyz": args.xyz,
        "outdir": str(outdir),
        "model": args.model,
        "device": args.device,
        "charge": args.charge,
        "spin_multiplicity": args.spin,
        "center_A": args.center,
        "k_eVA2": args.k,
        "temperature_K": args.temperature,
        "timestep_fs": args.timestep_fs,
        "run_start_unix": run_start_wall,
        "run_end_unix": run_end_wall,
        "run_start_utc": run_start_utc,
        "run_end_utc": run_end_utc,
        "wall_seconds": {
            "total": total_wall,
            "minimization": min_wall,
            "equilibration": eq_wall,
            "production": prod_wall,
        },
        "wall_minutes": {
            "total": total_wall / 60.0,
            "minimization": min_wall / 60.0,
            "equilibration": eq_wall / 60.0,
            "production": prod_wall / 60.0,
        },
        "steps": {
            "minimization_max_steps": args.min_steps,
            "equilibration": args.eq_steps,
            "production": args.prod_steps,
            "md_total": args.eq_steps + args.prod_steps,
        },
        "simulated_time_ps": {
            "equilibration": eq_ps,
            "production": prod_ps,
            "md_total": total_md_ps,
        },
        "performance": {
            "production_steps_per_second": (args.prod_steps / prod_wall) if prod_wall > 0 else None,
            "production_ps_per_hour": (prod_ps / prod_wall * 3600.0) if prod_wall > 0 else None,
            "production_ns_per_day": (prod_ps / 1000.0 / prod_wall * 86400.0) if prod_wall > 0 else None,
            "md_total_steps_per_second": ((args.eq_steps + args.prod_steps) / (eq_wall + prod_wall)) if (eq_wall + prod_wall) > 0 else None,
            "md_total_ps_per_hour": (total_md_ps / (eq_wall + prod_wall) * 3600.0) if (eq_wall + prod_wall) > 0 else None,
            "md_total_ns_per_day": (total_md_ps / 1000.0 / (eq_wall + prod_wall) * 86400.0) if (eq_wall + prod_wall) > 0 else None,
        },
        "outputs": {
            "colvar": str(outdir / "COLVAR"),
            "trajectory": str(outdir / "prod.traj"),
            "final_structure": str(outdir / "final.extxyz"),
            "md_log": str(outdir / "md.log"),
            "walltime_json": str(outdir / "walltime.json"),
        },
    }

    (outdir / "walltime.json").write_text(json.dumps(walltime, indent=2))

    try:
        metadata_path = outdir / "metadata.json"
        metadata_current = json.loads(metadata_path.read_text())
        metadata_current["walltime_json"] = str(outdir / "walltime.json")
        metadata_current["production_wall_seconds"] = prod_wall
        metadata_current["total_wall_seconds"] = total_wall
        metadata_path.write_text(json.dumps(metadata_current, indent=2))
    except Exception:
        pass

    print(f"[window] done: {outdir}")
    print(f"[window] production wall time: {prod_wall:.1f} s")
    print(f"[window] total wall time: {total_wall:.1f} s")
    print(f"[window] wrote: {outdir / 'COLVAR'}")
    print(f"[window] wrote: {outdir / 'final.extxyz'}")
    print(f"[window] wrote: {outdir / 'walltime.json'}")


def parse_colvar(path):
    """
    Parse PLUMED COLVAR file.

    Expected fields include xi and optionally dform/dbreak/umb.bias.
    Returns a dict field -> numpy array and metadata if available.
    """
    path = Path(path)
    fields = None
    data = []

    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith("#! FIELDS"):
                fields = line.split()[2:]
                continue
            if line.startswith("#"):
                continue
            parts = line.split()
            if fields is None:
                # Fallback for default PRINT ARG=dform,dbreak,xi,umb.bias
                fields = ["time", "dform", "dbreak", "xi", "umb.bias"][: len(parts)]
            data.append([float(x) for x in parts])

    if fields is None or len(data) == 0:
        raise ValueError(f"Could not parse COLVAR file: {path}")

    arr = np.array(data, dtype=float)
    if arr.shape[1] != len(fields):
        raise ValueError(f"COLVAR field/data mismatch in {path}: fields={fields}, shape={arr.shape}")

    return {field: arr[:, i] for i, field in enumerate(fields)}


def logsumexp(a, axis=None):
    a = np.asarray(a, dtype=float)
    amax = np.max(a, axis=axis, keepdims=True)
    out = amax + np.log(np.sum(np.exp(a - amax), axis=axis, keepdims=True))
    if axis is not None:
        out = np.squeeze(out, axis=axis)
    return out


def wham_1d(x_by_win, centers, kappas, temperature, n_bins, x_min=None, x_max=None, max_iter=20000, tol=1e-8):
    """
    Minimal 1D WHAM for harmonic umbrellas.

    Energies in eV, distances in A, kappas in eV/A^2.
    """
    beta = 1.0 / (K_B_EV_PER_K * temperature)

    all_x = np.concatenate(x_by_win)
    if x_min is None:
        x_min = float(np.min(all_x))
    if x_max is None:
        x_max = float(np.max(all_x))

    edges = np.linspace(x_min, x_max, n_bins + 1)
    dx = edges[1] - edges[0]
    bin_centers = 0.5 * (edges[:-1] + edges[1:])

    n_win = len(x_by_win)
    N_i = np.array([len(x) for x in x_by_win], dtype=float)

    H_i = np.zeros((n_win, n_bins), dtype=float)
    for i, x in enumerate(x_by_win):
        H_i[i], _ = np.histogram(x, bins=edges)

    H = H_i.sum(axis=0)
    valid = H > 0

    x = bin_centers[valid]
    H = H[valid]

    u_ib = np.zeros((n_win, len(x)), dtype=float)
    for i, (c, k) in enumerate(zip(centers, kappas)):
        u_ib[i] = beta * 0.5 * k * (x - c) ** 2

    f_i = np.zeros(n_win, dtype=float)
    log_N = np.log(N_i)
    log_H = np.log(H)
    log_dx = math.log(dx)

    for it in range(max_iter):
        log_denom = logsumexp(log_N[:, None] + f_i[:, None] - u_ib, axis=0)
        log_p_unnorm = log_H - log_denom

        log_norm = logsumexp(log_p_unnorm + log_dx)
        log_p = log_p_unnorm - log_norm

        f_new = np.zeros_like(f_i)
        for i in range(n_win):
            f_new[i] = -logsumexp(log_p - u_ib[i] + log_dx)

        f_new -= f_new[0]
        delta = np.max(np.abs(f_new - f_i))
        f_i = f_new
        if delta < tol:
            break

    pmf_eV = -1.0 / beta * log_p
    pmf_eV -= np.min(pmf_eV)

    return x, pmf_eV, H, f_i, it + 1, dx


def run_wham(args):
    cv_files = []
    for item in args.cv_files:
        matches = sorted(glob.glob(item))
        if matches:
            cv_files.extend(matches)
        else:
            cv_files.append(item)
    cv_files = sorted(cv_files)

    if not cv_files:
        raise ValueError("No COLVAR files found.")

    x_by_win = []
    centers = []
    kappas = []

    print(f"[wham] reading {len(cv_files)} COLVAR files")
    for path in cv_files:
        col = parse_colvar(path)
        if "xi" not in col:
            raise KeyError(f"'xi' column not found in {path}. Available columns: {list(col.keys())}")
        xi = np.asarray(col["xi"], dtype=float)

        # Metadata lives in metadata.json next to COLVAR.
        meta_path = Path(path).parent / "metadata.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Missing metadata.json next to {path}")
        meta = json.loads(meta_path.read_text())

        center = float(meta["center_A"])
        k = float(meta["k_eVA2"])

        # Optional discard, useful if COLVAR includes some early transients.
        if args.discard > 0:
            xi = xi[args.discard:]

        x_by_win.append(xi)
        centers.append(center)
        kappas.append(k)

        print(
            f"[wham] {path}: N={len(xi)}, center={center:.4f}, "
            f"k={k:.4f}, xi_mean={np.mean(xi):.4f}, xi_std={np.std(xi):.4f}"
        )

    x, pmf_eV, H, f_i, n_iter, dx = wham_1d(
        x_by_win=x_by_win,
        centers=np.array(centers, dtype=float),
        kappas=np.array(kappas, dtype=float),
        temperature=args.temperature,
        n_bins=args.bins,
        x_min=args.x_min,
        x_max=args.x_max,
        max_iter=args.max_iter,
        tol=args.tol,
    )

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    pmf_path = outdir / "pmf.csv"
    with open(pmf_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["xi_A", "pmf_eV", "pmf_kcal_mol", "hist_counts"])
        for xi, e, h in zip(x, pmf_eV, H):
            writer.writerow([f"{xi:.10f}", f"{e:.12f}", f"{e * EV_TO_KCAL_MOL:.12f}", int(h)])

    summary = {
        "n_windows": len(cv_files),
        "temperature_K": args.temperature,
        "bins": args.bins,
        "iterations": n_iter,
        "bin_width_A": dx,
        "pmf_range_kcal_mol": float(np.max(pmf_eV) * EV_TO_KCAL_MOL),
        "cv_files": cv_files,
    }
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2))

    print(f"[wham] wrote {pmf_path}")
    print(f"[wham] PMF range = {summary['pmf_range_kcal_mol']:.3f} kcal/mol")
    print(f"[wham] iterations = {n_iter}")


def build_parser():
    parser = argparse.ArgumentParser(description="ASE+PLUMED+UMA umbrella sampling.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("window", help="Run one umbrella window.")
    p.add_argument("--xyz", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--forming", nargs=2, required=True, help="0-based ASE indices for forming bond.")
    p.add_argument("--breaking", nargs=2, required=True, help="0-based ASE indices for breaking bond.")
    p.add_argument("--center", type=float, required=True, help="Umbrella center for xi in Angstrom.")
    p.add_argument("--k", type=float, default=5.0, help="Kappa in eV/A^2.")
    p.add_argument("--model", default="uma-s-1p2")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--charge", type=int, default=0)
    p.add_argument("--spin", type=int, default=1)
    p.add_argument("--cell", type=float, default=None, help="Optional cubic cell length in Angstrom.")
    p.add_argument("--no-mic", action="store_true", help="Do not use MIC for diagnostic xi printed before MD.")
    p.add_argument("--temperature", type=float, default=300.0)
    p.add_argument("--timestep-fs", type=float, default=0.5)
    p.add_argument("--friction-per-fs", type=float, default=0.01)
    p.add_argument("--min-steps", type=int, default=0)
    p.add_argument("--min-fmax", type=float, default=0.2)
    p.add_argument("--eq-steps", type=int, default=10000, help="10000 at 0.5 fs = 5 ps.")
    p.add_argument("--prod-steps", type=int, default=20000, help="20000 at 0.5 fs = 10 ps.")
    p.add_argument("--traj-interval", type=int, default=200)
    p.add_argument("--colvar-stride", type=int, default=20)
    p.add_argument("--log-interval", type=int, default=200)

    w = sub.add_parser("wham", help="Simple WHAM analysis from PLUMED COLVAR files.")
    w.add_argument("--cv-files", nargs="+", required=True, help='List or glob, e.g. "umbrella/win_*/COLVAR"')
    w.add_argument("--out", required=True)
    w.add_argument("--temperature", type=float, default=300.0)
    w.add_argument("--bins", type=int, default=120)
    w.add_argument("--x-min", type=float, default=None)
    w.add_argument("--x-max", type=float, default=None)
    w.add_argument("--discard", type=int, default=0, help="Discard this many COLVAR rows per window.")
    w.add_argument("--max-iter", type=int, default=20000)
    w.add_argument("--tol", type=float, default=1e-8)

    return parser


def main():
    args = build_parser().parse_args()
    if args.command == "window":
        run_window(args)
    elif args.command == "wham":
        run_wham(args)
    else:
        raise ValueError(args.command)


if __name__ == "__main__":
    main()
