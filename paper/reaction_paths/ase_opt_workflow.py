"""Shared ASE geometry optimization (custom calculator via factory)."""

from __future__ import annotations

import os
from argparse import ArgumentParser
from collections.abc import Callable
from typing import Any, TypeAlias

from ase import Atoms, units
from ase.calculators.calculator import Calculator
from ase.io import read, write
from ase.optimize import BFGS, BFGSLineSearch, FIRE, GPMin, LBFGS, MDMin
from ase.optimize.optimize import Optimizer

CalculatorFactory: TypeAlias = Callable[[], Calculator]

SUPPORTED_OPTIMIZERS = (
    "fire",
    "bfgs",
    "lbfgs",
    "bfgslinesearch",
    "mdmin",
    "gpmin",
)


def add_common_ase_opt_arguments(parser: ArgumentParser) -> None:
    parser.add_argument(
        "--structure",
        type=str,
        required=True,
        help="Initial geometry (e.g. XYZ).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Directory for optimized XYZ, trajectory, and log.",
    )
    parser.add_argument(
        "--output-name",
        type=str,
        default="opt.xyz",
        help="Name of the final single-frame XYZ under output-dir.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=200,
        help="Maximum optimizer steps.",
    )
    parser.add_argument(
        "--fmax",
        type=float,
        default=0.05,
        help="Force convergence threshold in eV/Angstrom.",
    )
    parser.add_argument(
        "--optimizer",
        type=str,
        default="fire",
        choices=SUPPORTED_OPTIMIZERS,
        help="ASE optimizer (fire, bfgs, lbfgs, bfgslinesearch, mdmin, gpmin).",
    )
    parser.add_argument(
        "--maxstep",
        type=float,
        default=0.2,
        help="Maximum displacement per optimization step (Angstrom).",
    )
    parser.add_argument(
        "--lbfgs-memory",
        type=int,
        default=10,
        help="History length for LBFGS (ignored by other optimizers).",
    )
    parser.add_argument(
        "--trajectory-name",
        type=str,
        default="opt.traj",
        help="ASE trajectory file name under output-dir.",
    )
    parser.add_argument(
        "--log-name",
        type=str,
        default="opt.log",
        help="Optimizer log file name under output-dir.",
    )


def print_common_ase_opt_banner(args) -> None:
    print(f"ASE optimization: {args.structure}")
    print(f"Output directory: {args.output_dir}")
    print(f"Output XYZ name: {args.output_name}")
    print(f"Optimizer: {args.optimizer}")
    print(f"steps: {args.steps}, fmax: {args.fmax} eV/Å, maxstep: {args.maxstep} Å")
    if args.optimizer == "lbfgs":
        print(f"LBFGS memory: {args.lbfgs_memory}")


def load_structure(path: str) -> Atoms:
    return read(path)


def make_ase_optimizer(
    atoms: Atoms,
    name: str,
    *,
    trajectory: str | None = None,
    logfile: str | None = None,
    maxstep: float = 0.2,
    lbfgs_memory: int = 10,
    extra_optimizer_kwargs: dict[str, Any] | None = None,
) -> Optimizer:
    """Build an ASE optimizer for ``atoms`` (or another ASE dynamics object)."""
    name_l = name.lower()
    kw = dict(extra_optimizer_kwargs or {})
    common = {"trajectory": trajectory, "logfile": logfile}
    stepped = {**common, "maxstep": maxstep, **kw}

    if name_l == "fire":
        return FIRE(atoms, **stepped)
    if name_l == "bfgs":
        return BFGS(atoms, **stepped)
    if name_l == "lbfgs":
        kw.setdefault("memory", lbfgs_memory)
        return LBFGS(atoms, **stepped)
    if name_l == "bfgslinesearch":
        return BFGSLineSearch(atoms, **stepped)
    if name_l == "mdmin":
        return MDMin(atoms, **stepped)
    if name_l == "gpmin":
        return GPMin(atoms, **common, **kw)

    supported = ", ".join(SUPPORTED_OPTIMIZERS)
    raise ValueError(f"Invalid optimizer: {name!r}. Choose one of: {supported}")


def _write_result_xyz(
    path: str,
    atoms: Atoms,
    *,
    energy_ha: float,
    energy_ev: float,
) -> None:
    out = atoms.copy()
    out.calc = None
    comment = f"energy_Ha={energy_ha:.12f} energy_eV={energy_ev:.12f}"
    write(path, out, comment=comment)


def run_ase_opt_workflow(
    atoms: Atoms,
    calculator_factory: CalculatorFactory,
    *,
    output_dir: str,
    output_name: str = "opt.xyz",
    steps: int = 200,
    fmax: float = 0.05,
    optimizer: str = "fire",
    maxstep: float = 0.2,
    lbfgs_memory: int = 10,
    trajectory_name: str = "opt.traj",
    log_name: str = "opt.log",
    extra_optimizer_kwargs: dict[str, Any] | None = None,
) -> tuple[bool, float, Atoms]:
    """
    Optimize ``atoms`` with an ASE optimizer and a calculator from ``calculator_factory``.

    Returns (converged, final_energy_hartree, final_atoms) where ``final_atoms`` has no
    calculator attached. Energies are taken from the calculator (eV) and also stored in
    Hartree on ``final_atoms.info``.
    """
    os.makedirs(output_dir, exist_ok=True)
    out_xyz = os.path.join(output_dir, output_name)
    traj_path = os.path.join(output_dir, trajectory_name)
    log_path = os.path.join(output_dir, log_name)

    opt_atoms = atoms.copy()
    opt_atoms.calc = calculator_factory()

    opt = make_ase_optimizer(
        opt_atoms,
        optimizer,
        trajectory=traj_path,
        logfile=log_path,
        maxstep=maxstep,
        lbfgs_memory=lbfgs_memory,
        extra_optimizer_kwargs=extra_optimizer_kwargs,
    )
    converged = bool(opt.run(fmax=fmax, steps=steps))

    energy_ev = float(opt_atoms.get_potential_energy())
    energy_ha = energy_ev / float(units.Hartree)

    _write_result_xyz(out_xyz, opt_atoms, energy_ha=energy_ha, energy_ev=energy_ev)

    final = opt_atoms.copy()
    final.calc = None
    final.info["energy_Ha"] = energy_ha
    final.info["energy_eV"] = energy_ev
    return converged, energy_ha, final
