"""Shared ASE NEB pipeline: interpolate → relax → climbing-image refinement."""

from __future__ import annotations

import os
from argparse import ArgumentParser
from collections.abc import Callable
from typing import TypeAlias

import matplotlib.pyplot as plt
from ase.atoms import Atoms
from ase.calculators.calculator import Calculator
from ase.io import read, write
from ase.io.trajectory import Trajectory
from ase.mep import NEB
from ase.optimize import BFGS, FIRE

CalculatorFactory: TypeAlias = Callable[[], Calculator]


def add_common_neb_arguments(parser: ArgumentParser) -> None:
    parser.add_argument("--reactant", type=str, required=True)
    parser.add_argument("--product", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--n-images", type=int, required=True)
    parser.add_argument("--interpolation", type=str, default="idpp")
    parser.add_argument("--optimizer", type=str, default="fire")
    parser.add_argument("--relax-fmax", type=float, default=0.20)
    parser.add_argument("--relax-steps", type=int, default=1000)
    parser.add_argument("--ci-fmax", type=float, default=0.10)
    parser.add_argument("--ci-steps", type=int, default=1000)
    parser.add_argument("--savefig", action="store_true")
    parser.add_argument(
        "--pre-maxstep",
        type=float,
        default=0.03,
        help="Optimizer max step during pre-CI relaxation.",
    )
    parser.add_argument(
        "--ci-maxstep",
        type=float,
        default=0.02,
        help="Optimizer max step during climbing-image stage.",
    )


def prepare_images(
    reactant: Atoms,
    product: Atoms,
    n_images: int,
    calculator_factory: CalculatorFactory,
    *,
    check_charge_spin: bool = False,
) -> list[Atoms]:
    if check_charge_spin:
        assert reactant.info.get("charge", 0) == product.info.get("charge", 0), (
            "Charge mismatch"
        )
        assert reactant.info.get("spin", 1) == product.info.get("spin", 1), (
            "Spin mismatch"
        )
    images = [reactant]
    images += [reactant.copy() for _ in range(n_images)]
    images += [product]
    for image in images:
        image.calc = calculator_factory()
    return images


def _make_optimizer(
    neb: NEB,
    name: str,
    trajectory: str,
    maxstep: float,
    logfile: str,
):
    name_l = name.lower()
    if name_l == "fire":
        return FIRE(neb, maxstep=maxstep, trajectory=trajectory, logfile=logfile)
    if name_l == "bfgs":
        return BFGS(neb, maxstep=maxstep, trajectory=trajectory, logfile=logfile)
    raise ValueError(f"Invalid optimizer: {name}")

def strip_atoms_info(atoms):
    atoms = atoms.copy()
    atoms.info = {}
    return atoms

def run_neb_workflow(
    images: list[Atoms],
    *,
    output_dir: str,
    n_images: int,
    interpolation: str = "idpp",
    optimizer: str = "fire",
    relax_fmax: float = 0.20,
    relax_steps: int = 1000,
    ci_fmax: float = 0.10,
    ci_steps: int | None = 1000,
    savefig: bool = False,
    pre_maxstep: float = 0.03,
    ci_maxstep: float = 0.02,
) -> None:
    os.makedirs(output_dir, exist_ok=True)

    neb = NEB(
        images,
        climb=False,
        method="improvedtangent",
        k=0.1,
        remove_rotation_and_translation=True,
    )
    if interpolation == "linear":
        neb.interpolate()
    else:
        neb.interpolate(method=interpolation)

    pre_traj = os.path.join(output_dir, "neb_pre.traj")
    opt = _make_optimizer(
        neb, optimizer, pre_traj, pre_maxstep, os.path.join(output_dir, f"neb_pre_{optimizer}.log"),
    )
    opt.run(fmax=relax_fmax, steps=relax_steps)

    traj = Trajectory(pre_traj)
    traj = traj[-n_images - 2 :]
    traj = [strip_atoms_info(atoms) for atoms in traj]
    write(os.path.join(output_dir, "neb_pre.xyz"), traj)

    ci_kwargs = {"steps": ci_steps} if ci_steps is not None else {}

    neb = NEB(
        images,
        climb=True,
        method="improvedtangent",
        k=0.1,
        remove_rotation_and_translation=True,
    )
    ci_traj = os.path.join(output_dir, "neb_ci.traj")
    opt = _make_optimizer(neb, optimizer, ci_traj, ci_maxstep, os.path.join(output_dir, f"neb_ci_{optimizer}.log"))
    opt.run(fmax=ci_fmax, **ci_kwargs)

    traj = Trajectory(ci_traj)
    traj = traj[-n_images - 2 :]
    traj = [strip_atoms_info(atoms) for atoms in traj]
    write(os.path.join(output_dir, "neb_ci.xyz"), traj)

    if savefig:
        final_images = images
        init_energy = final_images[0].get_potential_energy()
        energies = [
            image.get_potential_energy() - init_energy for image in final_images
        ]
        plt.figure()
        plt.plot(energies)
        plt.ylabel("Energy (eV)")
        plt.xlabel("Step")
        plt.savefig(os.path.join(output_dir, "neb_ci.png"))


def print_common_banner(args) -> None:
    print(f"Running NEB for {args.reactant} to {args.product}")
    print(f"Output directory: {args.output_dir}")
    print(f"Number of images: {args.n_images}")
    print(f"Interpolation: {args.interpolation}")
    print(f"Optimizer: {args.optimizer}")
    print(f"Relax Fmax: {args.relax_fmax}")
    print(f"Relax steps: {args.relax_steps}")
    print(f"CI Fmax: {args.ci_fmax}")
    print(f"CI steps: {args.ci_steps}")
    print(f"Save figure: {args.savefig}")


def load_endpoints(reactant_path: str, product_path: str) -> tuple[Atoms, Atoms]:
    return read(reactant_path), read(product_path)
