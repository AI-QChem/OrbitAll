from __future__ import annotations

import argparse

from ase.atoms import Atoms
from pyscf import gto
from gpu4pyscf.dft import rks, uks
from gpu4pyscf.tools.ase_interface import PySCF

from neb_workflow import (
    add_common_neb_arguments,
    load_endpoints,
    prepare_images,
    print_common_banner,
    run_neb_workflow,
)

# Keys must match gpu4pyscf.solvent.smd.solvent_db (lowercase).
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
    parser = argparse.ArgumentParser(description="NEB with GPU4PySCF (DFT on GPU).")
    add_common_neb_arguments(parser)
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
        "--check-charge-spin",
        action="store_true",
        help="Assert reactant/product charge and spin match (see neb_workflow).",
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

    print_common_banner(args)
    smd_key = _SMD_SOLVENT_ALIASES[args.smd_solvent]
    print(
        f"GPU4PySCF: basis={args.basis}, xc={args.xc}, "
        f"density_fit={not args.no_density_fit}, "
        f"SMD={smd_key or 'off'}"
    )
    if args.charge is not None or args.spin is not None:
        print(f"Overrides: charge={args.charge}, spin={args.spin}")

    reactant, product = load_endpoints(args.reactant, args.product)
    if args.charge is not None:
        reactant.info["charge"] = args.charge
        product.info["charge"] = args.charge
    if args.spin is not None:
        reactant.info["spin"] = args.spin
        product.info["spin"] = args.spin

    charge_i = int(reactant.info.get("charge", 0))
    spin_i = int(reactant.info.get("spin", 0))

    def make_calc() -> PySCF:
        mol = _atoms_to_mole(reactant, args.basis, charge_i, spin_i)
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

    images = prepare_images(
        reactant,
        product,
        args.n_images,
        make_calc,
        check_charge_spin=args.check_charge_spin,
    )

    run_neb_workflow(
        images,
        output_dir=args.output_dir,
        n_images=args.n_images,
        interpolation=args.interpolation,
        optimizer=args.optimizer,
        relax_fmax=args.relax_fmax,
        relax_steps=args.relax_steps,
        ci_fmax=args.ci_fmax,
        ci_steps=args.ci_steps,
        savefig=args.savefig,
        pre_maxstep=args.pre_maxstep,
        ci_maxstep=args.ci_maxstep,
    )


if __name__ == "__main__":
    main()
