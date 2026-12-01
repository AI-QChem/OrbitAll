from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from ase.atoms import Atoms
from pyscf import gto
from gpu4pyscf.dft import rks, uks
from gpu4pyscf.tools.ase_interface import PySCF

from ase_opt_workflow import (
    add_common_ase_opt_arguments,
    load_structure,
    print_common_ase_opt_banner,
    run_ase_opt_workflow,
)

_SMD_SOLVENT_ALIASES: dict[str, str | None] = {
    "vacuum": None,
    "water": "water",
    "methanol": "methanol",
    "toluene": "toluene",
    "acetonitrile": "acetonitrile",
    "acetone": "acetone",
    "benzene": "benzene",
    "tetrahydrofuran": "tetrahydrofuran",
    "2-propanol": "2-propanol",
}


def _atoms_to_mole(atoms: Atoms, basis: str, charge: int, spin: int) -> gto.Mole:
    mol = gto.Mole()
    mol.atom = list(zip(atoms.get_chemical_symbols(), atoms.get_positions()))
    mol.basis = basis
    mol.charge = charge
    mol.spin = spin
    mol.build(unit="Ang", verbose=0)
    return mol


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Geometry optimization with GPU4PySCF (DFT on GPU)."
    )
    add_common_ase_opt_arguments(parser)
    parser.add_argument(
        "--basis",
        type=str,
        default="def2-tzvpd",
        help="Basis set for pyscf.gto.Mole.",
    )
    parser.add_argument(
        "--xc",
        type=str,
        default="wB97M-V",
        help="XC functional for RKS/UKS.",
    )
    parser.add_argument(
        "--no-density-fit",
        action="store_true",
        help="Disable density fitting (no density_fit() before to_gpu()).",
    )
    parser.add_argument(
        "--charge",
        type=int,
        default=None,
        help="Override molecular charge (default: atoms.info['charge'] or 0).",
    )
    parser.add_argument(
        "--spin",
        type=int,
        default=None,
        help="PySCF spin (nalpha-nbeta); 0 for closed shell. "
        "Default: atoms.info['spin'] or 0.",
    )
    parser.add_argument(
        "--smd-solvent",
        type=str,
        default="vacuum",
        choices=tuple(_SMD_SOLVENT_ALIASES),
        help=(
            "SMD implicit solvent (gpu4pyscf); 'vacuum' disables solvation. "
            "Other literal names from solvent_db can be added to _SMD_SOLVENT_ALIASES."
        ),
    )
    args = parser.parse_args()

    print_common_ase_opt_banner(args)
    smd_key = _SMD_SOLVENT_ALIASES[args.smd_solvent]
    print(
        f"GPU4PySCF: basis={args.basis}, xc={args.xc}, "
        f"density_fit={not args.no_density_fit}, "
        f"SMD={smd_key or 'off'}"
    )
    if args.charge is not None or args.spin is not None:
        print(f"Overrides: charge={args.charge}, spin={args.spin}")

    atoms = load_structure(args.structure)
    if args.charge is not None:
        atoms.info["charge"] = args.charge
    if args.spin is not None:
        atoms.info["spin"] = args.spin

    charge_i = int(atoms.info.get("charge", 0))
    spin_i = int(atoms.info.get("spin", 0))

    def make_calc() -> PySCF:
        mol = _atoms_to_mole(atoms, args.basis, charge_i, spin_i)
        if spin_i == 0:
            mf = rks.RKS(mol, xc=args.xc)
        else:
            mf = uks.UKS(mol, xc=args.xc)
        if not args.no_density_fit:
            mf = mf.density_fit()
        mf = mf.to_gpu()
        if smd_key is not None:
            mf = mf.SMD(solvent=smd_key)
            mf.with_solvent.lebedev_order = 29
            mf.with_solvent.method = "SMD"
        return PySCF(method=mf)

    output_path = Path(args.output_dir) / args.output_name
    fail_flag = output_path.with_suffix(".OPT_FAIL")

    try:
        converged, energy_ha, final = run_ase_opt_workflow(
            atoms,
            make_calc,
            output_dir=args.output_dir,
            output_name=args.output_name,
            steps=args.steps,
            fmax=args.fmax,
            optimizer=args.optimizer,
            maxstep=args.maxstep,
            lbfgs_memory=args.lbfgs_memory,
            trajectory_name=args.trajectory_name,
            log_name=args.log_name,
        )
    except Exception as exc:
        print(f"\nOptimization FAILED: {exc}", file=sys.stderr)
        os.makedirs(args.output_dir, exist_ok=True)
        fail_flag.touch()
        sys.exit(1)

    if not converged:
        print("\nOptimization did NOT converge within the step limit.")
        fail_flag.touch()
        sys.exit(1)

    print(f"\nOptimization converged.  Energy: {energy_ha:.10f} Eh")

    if fail_flag.exists():
        fail_flag.unlink()


if __name__ == "__main__":
    main()
