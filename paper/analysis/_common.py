"""Shared paths and helpers for the NCS revision data-extraction scripts.

All scripts READ from the original folders under the project root and WRITE only
inside results/. Original files are never modified.
"""
from __future__ import annotations

import csv
import json
import re
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------- paths
RESULTS = Path(__file__).resolve().parents[1]          # .../orbitall/results
ROOT = RESULTS.parent                                  # .../orbitall  (originals live here)
EXTRACTED = RESULTS / "extracted"
SOURCE_DATA = RESULTS / "source_data"
ZENODO = RESULTS / "zenodo"

# original (read-only) inputs
NEB_REF = ROOT / "neb_old" / "neb"                     # GPU4PySCF wB97M-V/def2-TZVPD/SMD reference runs (GH200; all solvents)
NEB_REF_H200 = ROOT / "neb_real" / "neb"               # same reference protocol re-run on 1x H200 + 32 cores with
                                                       # job wall-time records (water/methanol/toluene; Fig. 2G)
H200_REF_SOLVENTS = ("water", "methanol", "toluene")
ORB_H200 = ROOT / "neb_example"                        # OrbitAll Claisen NEB re-run on 1x H200 + 32 cores with
                                                       # walltime.json + SLURM stdout (water/methanol/toluene; Fig. 2G)
H200_ORB_SOLVENTS = ("water", "methanol", "toluene")
CLAISEN_ORB = ROOT / "claisen_apte_orbitall_final"     # OrbitAll Claisen runs
DA_ORB = ROOT / "diels_alder_orbitall_final"           # OrbitAll Diels-Alder runs
DA_REF = ROOT / "neb_diels_alder" / "neb_diels_alder"   # GPU4PySCF reference Diels-Alder runs (<solvent>_pd_tight)
DA_UMA = ROOT / "diels_alder_uma"                      # UMA-s-1p2 Diels-Alder run (vacuum)
NEB_FIG = ROOT / "neb_figure" / "neb_figure"           # TS files actually used in Fig. 2 / SI Fig. 8
UMA = ROOT / "claisen_uma_umbrella" / "claisen_uma_umbrella"
NOTEBOOKS = ROOT / "notebooks"

# ---------------------------------------------------------------- units
HARTREE_TO_KCAL = 627.509474   # CODATA 2018
EV_TO_KCAL = 23.060547830619   # 1 eV in kcal/mol
HARTREE_TO_EV = 27.211386245988
BOHR_TO_ANG = 0.529177210903

# Claisen rearrangement of allyl p-tolyl ether: atom indices (0-based) used in the paper
CLAISEN_CO_BOND = (6, 7)   # breaking C-O
CLAISEN_CC_BOND = (1, 9)   # forming C-C
# Diels-Alder cyclopentadiene + methyl vinyl ketone: forming C-C bonds (0-based; atoms 2-6 and 5-7 1-based)
DA_CC1_BOND = (1, 5)
DA_CC2_BOND = (4, 6)

# solvent -> (OrbitAll folder suffix, reference folder)
CLAISEN_SOLVENTS = {
    "vacuum":       ("vac", "vacuum_pd"),
    "water":        ("wat", "water_pd"),
    "methanol":     ("met", "methanol_pd"),
    "toluene":      ("tol", "toluene_pd"),
    "acetonitrile": ("acn", "acetonitrile_pd"),
    "acetone":      ("act", "acetone_pd"),
    "benzene":      ("bzn", "benzene_pd"),
    "isopropanol":  ("isp", "isopropanol_pd"),
}
FIG2_SOLVENTS = ["water", "methanol", "toluene"]       # Fig. 2D-G
DA_SOLVENTS = {"vacuum": "vac", "water": "wat", "methanol": "met", "toluene": "tol"}


# ---------------------------------------------------------------- io helpers
_E_HA = re.compile(r"energy_(?:hartree|Ha)=(-?\d+\.\d+(?:[eE][-+]?\d+)?)")


def xyz_energy_hartree(path: Path) -> float:
    """Energy (Hartree) stored in the comment line of an (ext)XYZ file."""
    with open(path) as f:
        f.readline()
        comment = f.readline()
    m = _E_HA.search(comment)
    if not m:
        raise ValueError(f"No energy_hartree/energy_Ha in comment line of {path}")
    return float(m.group(1))


def read_xyz(path: Path):
    """Return (symbols, positions[Å]) of the FIRST frame of an XYZ file."""
    with open(path) as f:
        n = int(f.readline())
        f.readline()
        sym, pos = [], []
        for _ in range(n):
            p = f.readline().split()
            sym.append(p[0])
            pos.append([float(x) for x in p[1:4]])
    return sym, np.array(pos)


def read_xyz_frames(path: Path):
    """All frames of a multi-frame XYZ: list of (symbols, positions, comment)."""
    frames = []
    with open(path) as f:
        while True:
            line = f.readline()
            if not line.strip():
                break
            n = int(line)
            comment = f.readline().rstrip("\n")
            sym, pos = [], []
            for _ in range(n):
                p = f.readline().split()
                sym.append(p[0])
                pos.append([float(x) for x in p[1:4]])
            frames.append((sym, np.array(pos), comment))
    return frames


def write_xyz(path: Path, symbols, positions, comment: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="\n") as f:
        f.write(f"{len(symbols)}\n{comment}\n")
        for s, p in zip(symbols, positions):
            f.write(f"{s:<2s} {p[0]:16.8f} {p[1]:16.8f} {p[2]:16.8f}\n")


def write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))


# ---------------------------------------------------------------- geometry
def bond_length(pos: np.ndarray, i: int, j: int) -> float:
    return float(np.linalg.norm(pos[i] - pos[j]))


def kabsch_rmsd(target: np.ndarray, mobile: np.ndarray) -> float:
    """RMSD (Å) after optimal superposition of mobile onto target (same as gen_overlap_*.ipynb)."""
    P = np.asarray(target, float)
    Q = np.asarray(mobile, float)
    Pc, Qc = P - P.mean(0), Q - Q.mean(0)
    H = Qc.T @ Pc
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    Qa = Qc @ R + P.mean(0)
    return float(np.sqrt(np.mean(np.sum((P - Qa) ** 2, axis=1))))


# ---------------------------------------------------------------- ASE optimizer logs
_LOG_LINE = re.compile(r"^\s*(\w+):\s+(\d+)\s+(\d{2}):(\d{2}):(\d{2})\s+(-?\d+\.\d+)\s+(\d+\.\d+)")


def parse_ase_optimizer_log(path: Path) -> dict:
    """Parse an ASE optimizer logfile (BFGS/FIRE ...).

    Returns optimizer name, number of logged steps, wall-clock span between the first
    and last logged step (s; midnight roll-over handled), mean seconds per step, final
    energy (eV) and final fmax. Note: the span excludes the force call that precedes
    step 0, so `span_plus_one_step_s` (span + mean step) is the better total estimate.
    """
    return parse_ase_optimizer_lines(Path(path).read_text().splitlines())


def split_optimizer_runs(path: Path) -> list[list[str]]:
    """Split a stdout/SLURM file into the separate optimizer runs it contains (each restarts at step 0)."""
    runs: list[list[str]] = []
    for line in Path(path).read_text(errors="replace").splitlines():
        m = _LOG_LINE.match(line)
        if m:
            if int(m.group(2)) == 0:
                runs.append([])
            if runs:
                runs[-1].append(line)
    return runs


def parse_ase_optimizer_lines(lines) -> dict:
    """Same as parse_ase_optimizer_log, for an iterable of log lines."""
    rows = []
    for line in lines:
        m = _LOG_LINE.match(line)
        if m:
            rows.append(m.groups())
    if not rows:
        return {"optimizer": None, "n_steps": 0, "span_s": float("nan"),
                "mean_step_s": float("nan"), "span_plus_one_step_s": float("nan"),
                "final_energy_eV": float("nan"), "final_fmax": float("nan")}
    t0 = datetime(2000, 1, 1)
    times, prev, day = [], None, 0
    for r in rows:
        t = t0 + timedelta(days=day, hours=int(r[2]), minutes=int(r[3]), seconds=int(r[4]))
        if prev is not None and t < prev:          # crossed midnight
            day += 1
            t += timedelta(days=1)
        times.append(t)
        prev = t
    span = (times[-1] - times[0]).total_seconds()
    n_int = len(times) - 1
    mean_step = span / n_int if n_int > 0 else float("nan")
    return {
        "optimizer": rows[0][0],
        "n_steps": int(rows[-1][1]),
        "span_s": span,
        "mean_step_s": mean_step,
        "span_plus_one_step_s": span + (mean_step if n_int > 0 else 0.0),
        "final_energy_eV": float(rows[-1][5]),
        "final_fmax": float(rows[-1][6]),
    }
