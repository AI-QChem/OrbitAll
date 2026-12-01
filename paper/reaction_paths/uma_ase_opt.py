"""ASE geometry optimization with FAIR Chem MLIP (UMA / OMOL task)."""

import argparse
import os
import sys

from fairchem.core import FAIRChemCalculator, pretrained_mlip

from ase_opt_workflow import (
    add_common_ase_opt_arguments,
    load_structure,
    print_common_ase_opt_banner,
    run_ase_opt_workflow,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="ASE optimization with FAIRChemCalculator (UMA / OMOL).",
    )
    add_common_ase_opt_arguments(parser)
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

    print_common_ase_opt_banner(args)
    print(
        f"FAIRChem model: {args.model}, device: {args.device}, task: {args.task_name}",
    )

    predictor = pretrained_mlip.get_predict_unit(args.model, device=args.device)

    atoms = load_structure(args.structure)
    atoms.info.setdefault("charge", 0)
    atoms.info.setdefault("spin", 1)

    def make_calc():
        return FAIRChemCalculator(predictor, task_name=args.task_name)

    try:
        converged, e_ha, final = run_ase_opt_workflow(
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
    except Exception as e:
        print(e, file=sys.stderr)
        return 1

    e_ev = final.info["energy_eV"]
    out_path = os.path.join(args.output_dir, args.output_name)
    print(f"Wrote {out_path}")
    print(f"Final energy: {e_ha:.12f} Ha ({e_ev:.12f} eV)")
    if not converged:
        print(
            "Warning: optimizer did not meet convergence criteria.",
            file=sys.stderr,
        )
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
