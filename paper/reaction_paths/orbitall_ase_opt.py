"""ASE geometry optimization with OrbitAllCalculator."""

import argparse
import os
import sys

from orbitall.interface.ase import OrbitAllCalculator
from orbitall.models.wrappers import OrbitAllWrapper

from ase_opt_workflow import (
    add_common_ase_opt_arguments,
    load_structure,
    print_common_ase_opt_banner,
    run_ase_opt_workflow,
)

DEFAULT_PRETRAINED_PATH = "checkpoints/orbitall_t1xsolv_delta"  # unzip checkpoints_orbitall_t1xsolv_delta.zip from the Zenodo record


def make_orbitall_calculator(
    model,
    pretrained_path: str,
    *,
    device: str = "cuda",
    scratch_dir: str = "scratch",
    quiet_backend: bool = False,
) -> OrbitAllCalculator:
    return OrbitAllCalculator(
        model=model,
        config_file=os.path.join(pretrained_path, "config.json"),
        base_method="gxtb",
        solvation_model="gbe",
        mode="MD",
        device=device,
        scratch_dir=scratch_dir,
        quiet_backend=quiet_backend,
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="ASE optimization with OrbitAllCalculator.",
    )
    add_common_ase_opt_arguments(parser)
    parser.add_argument(
        "--solvent",
        type=str,
        default="vacuum",
        help="Solvent passed via atoms.info (e.g. vacuum, water, methanol).",
    )
    parser.add_argument(
        "--pretrained-path",
        type=str,
        default=DEFAULT_PRETRAINED_PATH,
        help="Directory with OrbitAll checkpoint (config.json, weights).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Torch device for OrbitAll and g-xTB backend.",
    )
    parser.add_argument(
        "--scratch-dir",
        type=str,
        default=None,
        help="g-xTB scratch directory (default: <output-dir>/scratch).",
    )
    parser.add_argument(
        "--quiet-backend",
        action="store_true",
        help="Suppress g-xTB subprocess output.",
    )
    args = parser.parse_args()

    scratch_dir = args.scratch_dir or os.path.join(args.output_dir, "scratch")

    print_common_ase_opt_banner(args)
    print(f"Solvent: {args.solvent}")
    print(f"OrbitAll checkpoint: {args.pretrained_path}")
    print(f"Device: {args.device}")
    print(f"g-xTB scratch: {scratch_dir}")

    model = OrbitAllWrapper.from_dir(args.pretrained_path)

    atoms = load_structure(args.structure)
    atoms.info.setdefault("charge", 0)
    atoms.info.setdefault("spin", 1)
    atoms.info["solvent"] = args.solvent

    def make_calc():
        return make_orbitall_calculator(
            model,
            args.pretrained_path,
            device=args.device,
            scratch_dir=scratch_dir,
            quiet_backend=args.quiet_backend,
        )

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
