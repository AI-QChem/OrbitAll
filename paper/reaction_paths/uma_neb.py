"""NEB with FAIR Chem MLIP (UMA / OMOL task)."""

import argparse

from fairchem.core import FAIRChemCalculator, pretrained_mlip

from neb_workflow import (
    add_common_neb_arguments,
    load_endpoints,
    prepare_images,
    print_common_banner,
    run_neb_workflow,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="NEB with FAIRChem MLIP.")
    add_common_neb_arguments(parser)
    parser.add_argument(
        "--model",
        type=str,
        default="uma-s-1p2",
        help="pretrained_mlip model id for get_predict_unit.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Torch device for the predictor.",
    )
    parser.add_argument(
        "--task-name",
        type=str,
        default="omol",
        help="FAIRChemCalculator task_name.",
    )
    args = parser.parse_args()

    print_common_banner(args)
    print(f"FAIRChem model: {args.model}, device: {args.device}, task: {args.task_name}")

    predictor = pretrained_mlip.get_predict_unit(args.model, device=args.device)

    reactant, product = load_endpoints(args.reactant, args.product)
    for atoms in (reactant, product):
        atoms.info.update({"charge": 0, "spin": 1})

    def make_calc():
        return FAIRChemCalculator(predictor, task_name=args.task_name)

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
