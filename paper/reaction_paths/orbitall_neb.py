"""NEB with OrbitAllCalculator."""

import argparse
import os

from orbitall.interface.ase import OrbitAllCalculator
from orbitall.models.wrappers import OrbitAllWrapper

from neb_workflow import (
    add_common_neb_arguments,
    load_endpoints,
    prepare_images,
    print_common_banner,
    run_neb_workflow,
)

DEFAULT_PRETRAINED_PATH = "checkpoints/orbitall_t1xsolv_delta"  # unzip checkpoints_orbitall_t1xsolv_delta.zip from the Zenodo record


def make_orbitall_calculator(model, pretrained_path: str) -> OrbitAllCalculator:
    return OrbitAllCalculator(
        model=model,
        config_file=os.path.join(pretrained_path, "config.json"),
        base_method="gxtb",
        solvation_model="gbe",
        mode="MD",
        device="cuda",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="NEB with OrbitAll.")
    add_common_neb_arguments(parser)
    parser.add_argument(
        "--solvent",
        type=str,
        default="vacuum",
        help="Solvent for the calculation.",
    )
    parser.add_argument(
        "--pretrained-path",
        type=str,
        default=DEFAULT_PRETRAINED_PATH,
        help="Directory with OrbitAll checkpoint (config.json, weights).",
    )
    args = parser.parse_args()

    print_common_banner(args)
    print(f"Solvent: {args.solvent}")
    print(f"OrbitAll checkpoint: {args.pretrained_path}")

    model = OrbitAllWrapper.from_dir(args.pretrained_path)

    reactant, product = load_endpoints(args.reactant, args.product)
    for atoms in (reactant, product):
        atoms.info.update({
            "charge": 0, "spin": 1,
            "solvent": args.solvent
        })

    def make_calc():
        return make_orbitall_calculator(model, args.pretrained_path)

    images = prepare_images(
        reactant,
        product,
        args.n_images,
        make_calc,
        check_charge_spin=True,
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
