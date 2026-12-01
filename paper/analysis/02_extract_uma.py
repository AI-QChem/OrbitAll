"""Extract UMA-s-1p2 explicit-solvent umbrella-sampling results (Fig. 2G, SI Figs 9-10).

Input (read-only): claisen_uma_umbrella/claisen_uma_umbrella/<solvent>/<window>/
    metadata.json, walltime.json, COLVAR, final.extxyz   (prod.traj not used)
    solvated/claisen_<solvent>_pd_{r,ts,p}_solvated.extxyz  (PACKMOL initial configurations)

Outputs (results/extracted/uma/):
    uma_windows.csv           one row per window: center, k, initial structure, wall times, xi statistics
    uma_walltime_totals.csv   per-solvent sum over the 31 windows (value used in Fig. 2G)
    pmf_<solvent>.csv         1D WHAM potential of mean force (production data only)
    pmf_summary.csv           barrier / reaction free energy read off the PMF

The WHAM routine is copied verbatim (math unchanged) from uma_umbrella.py (functions parse_colvar,
logsumexp, wham_1d), because importing that file requires fairchem.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from _common import EXTRACTED, UMA, write_csv

OUT = EXTRACTED / "uma"
SOLVENTS = ["water", "methanol", "toluene"]
K_B_EV_PER_K = 8.617333262145e-5        # as in uma_umbrella.py
EV_TO_KCAL_MOL = 23.060547830619        # as in uma_umbrella.py
COLVAR_STRIDE_STEPS = 20
EQ_STEPS = 10000                        # 5 ps at 0.5 fs (metadata: eq_steps)
DISCARD_ROWS = EQ_STEPS // COLVAR_STRIDE_STEPS   # = 500 rows -> keep production (10 ps) only
WHAM_BINS = 120                         # uma_umbrella.py default
TEMPERATURE = 300.0


# ---- copied from uma_umbrella.py ------------------------------------------------------------
def parse_colvar(path):
    fields, data = None, []
    with open(path) as f:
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
                fields = ["time", "dform", "dbreak", "xi", "umb.bias"][: len(parts)]
            data.append([float(x) for x in parts])
    arr = np.array(data, dtype=float)
    return {field: arr[:, i] for i, field in enumerate(fields)}


def logsumexp(a, axis=None):
    a = np.asarray(a, dtype=float)
    amax = np.max(a, axis=axis, keepdims=True)
    out = amax + np.log(np.sum(np.exp(a - amax), axis=axis, keepdims=True))
    if axis is not None:
        out = np.squeeze(out, axis=axis)
    return out


def wham_1d(x_by_win, centers, kappas, temperature, n_bins, x_min=None, x_max=None, max_iter=20000, tol=1e-8):
    beta = 1.0 / (K_B_EV_PER_K * temperature)
    all_x = np.concatenate(x_by_win)
    x_min = float(np.min(all_x)) if x_min is None else x_min
    x_max = float(np.max(all_x)) if x_max is None else x_max
    edges = np.linspace(x_min, x_max, n_bins + 1)
    dx = edges[1] - edges[0]
    bin_centers = 0.5 * (edges[:-1] + edges[1:])
    n_win = len(x_by_win)
    N_i = np.array([len(x) for x in x_by_win], dtype=float)
    H_i = np.zeros((n_win, n_bins))
    for i, x in enumerate(x_by_win):
        H_i[i], _ = np.histogram(x, bins=edges)
    H = H_i.sum(axis=0)
    valid = H > 0
    x = bin_centers[valid]
    H = H[valid]
    u_ib = np.zeros((n_win, len(x)))
    for i, (c, k) in enumerate(zip(centers, kappas)):
        u_ib[i] = beta * 0.5 * k * (x - c) ** 2
    f_i = np.zeros(n_win)
    log_N, log_H, log_dx = np.log(N_i), np.log(H), math.log(dx)
    for it in range(max_iter):
        log_denom = logsumexp(log_N[:, None] + f_i[:, None] - u_ib, axis=0)
        log_p_unnorm = log_H - log_denom
        log_p = log_p_unnorm - logsumexp(log_p_unnorm + log_dx)
        f_new = np.zeros_like(f_i)
        for i in range(n_win):
            # .item(): numpy>=2.5 refuses to store a shape-(1,) array in a scalar slot
            # (older numpy only warned); the value is identical.
            f_new[i] = -np.asarray(logsumexp(log_p - u_ib[i] + log_dx)).item()
        f_new -= f_new[0]
        delta = np.max(np.abs(f_new - f_i))
        f_i = f_new
        if delta < tol:
            break
    pmf_eV = -1.0 / beta * log_p
    pmf_eV -= np.min(pmf_eV)
    return x, pmf_eV, H, f_i, it + 1, dx
# ---------------------------------------------------------------------------------------------


windows, totals, pmf_summary = [], [], []
for solvent in SOLVENTS:
    xs, centers, kappas = [], [], []
    wall = []
    for wdir in sorted((UMA / solvent).iterdir(), key=lambda p: p.name):
        meta = json.loads((wdir / "metadata.json").read_text())
        wt = json.loads((wdir / "walltime.json").read_text())
        col = parse_colvar(wdir / "COLVAR")
        xi_prod = col["xi"][DISCARD_ROWS:]
        xs.append(xi_prod)
        centers.append(float(meta["center_A"]))
        kappas.append(float(meta["k_eVA2"]))
        wall.append(wt["wall_seconds"]["total"])
        windows.append({
            "solvent": solvent,
            "window": wdir.name,
            "initial_structure": Path(meta["input_xyz"]).name,
            "center_xi_A": meta["center_A"],
            "k_eV_per_A2": meta["k_eVA2"],
            "temperature_K": meta["temperature_K"],
            "timestep_fs": meta["timestep_fs"],
            "equilibration_ps": wt["simulated_time_ps"]["equilibration"],
            "production_ps": wt["simulated_time_ps"]["production"],
            "wall_total_s": f'{wt["wall_seconds"]["total"]:.1f}',
            "wall_equilibration_s": f'{wt["wall_seconds"]["equilibration"]:.1f}',
            "wall_production_s": f'{wt["wall_seconds"]["production"]:.1f}',
            "xi_mean_production_A": f"{xi_prod.mean():.4f}",
            "xi_std_production_A": f"{xi_prod.std():.4f}",
            "n_colvar_rows_production": len(xi_prod),
            "run_start_utc": wt["run_start_utc"],
        })
    totals.append({
        "solvent": solvent, "n_windows": len(wall),
        "wall_total_sum_s": f"{np.sum(wall):.1f}",
        "wall_total_sum_h": f"{np.sum(wall) / 3600:.2f}",
        "wall_per_window_mean_s": f"{np.mean(wall):.1f}",
        "wall_per_window_sd_s": f"{np.std(wall, ddof=1):.1f}",
        "hardware": "1x NVIDIA H200, 32 CPU cores (SLURM --gres=gpu:nvidia_h200:1, --cpus-per-task=32)",
    })

    x, pmf, H, _, n_iter, dx = wham_1d(xs, np.array(centers), np.array(kappas), TEMPERATURE, WHAM_BINS)
    pmf_kcal = pmf * EV_TO_KCAL_MOL
    write_csv(OUT / f"pmf_{solvent}.csv",
              [{"xi_A": f"{a:.6f}", "pmf_kcal_mol": f"{b:.6f}", "hist_counts": int(h)}
               for a, b, h in zip(x, pmf_kcal, H)])
    # xi = r_CC(forming) - r_CO(breaking): reactant basin xi > 0, product basin xi < 0
    react = x > 0.5
    prod = x < -0.5
    ts_region = (x > -0.6) & (x < 0.6)
    g_r = pmf_kcal[react].min()
    g_ts = pmf_kcal[ts_region].max()
    g_p = pmf_kcal[prod].min()
    pmf_summary.append({
        "solvent": solvent, "wham_bins": WHAM_BINS, "bin_width_A": f"{dx:.4f}", "wham_iterations": n_iter,
        "discarded_equilibration_rows_per_window": DISCARD_ROWS,
        "xi_at_TS_A": f"{x[ts_region][np.argmax(pmf_kcal[ts_region])]:.3f}",
        "barrier_dG_kcal_mol": f"{g_ts - g_r:.2f}",
        "reaction_dG_kcal_mol": f"{g_p - g_r:.2f}",
        "definition": "barrier = max PMF for |xi|<0.6 A minus min PMF for xi>0.5 A; reaction = min(xi<-0.5) - min(xi>0.5)",
    })

write_csv(OUT / "uma_windows.csv", windows)
write_csv(OUT / "uma_walltime_totals.csv", totals)
write_csv(OUT / "pmf_summary.csv", pmf_summary)
for r in totals:
    print(r)
for r in pmf_summary:
    print(r)
