"""Extract the transition state (highest-energy image) from a NEB trajectory."""

from __future__ import annotations

import argparse
from pathlib import Path

from ase.io import write
from ase.io.trajectory import Trajectory

HARTREE_TO_EV = 27.211386245988


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Find the TS image from a NEB trajectory and write it as XYZ.",
    )
    parser.add_argument(
        "--traj", type=str, required=True,
        help="Path to the NEB .traj file (e.g. neb_ci.traj).",
    )
    parser.add_argument(
        "--n-images", type=int, required=True,
        help="Number of intermediate NEB images (excluding endpoints).",
    )
    parser.add_argument(
        "--output", type=str, required=True,
        help="Output XYZ path for the transition-state structure.",
    )
    args = parser.parse_args()

    traj = Trajectory(args.traj)
    n_band = args.n_images + 2
    band = list(traj[-n_band:])

    energies = [img.get_potential_energy() for img in band]
    ts_idx = max(range(n_band), key=lambda i: energies[i])
    ts = band[ts_idx]
    ts_energy_ev = energies[ts_idx]
    ts_energy_hartree = ts_energy_ev / HARTREE_TO_EV

    print(f"Band energies (eV): {[f'{e:.6f}' for e in energies]}")
    print(f"TS is image {ts_idx} / {n_band - 1}")
    print(f"  Energy: {ts_energy_hartree:.10f} Eh ({ts_energy_ev:.6f} eV)")

    ts_out = ts.copy()
    ts_out.info = {}
    ts_out.info["energy"] = ts_energy_ev
    ts_out.info["energy_hartree"] = ts_energy_hartree

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write(str(output_path), ts_out, format="extxyz")
    print(f"  Written to: {output_path}")


if __name__ == "__main__":
    main()
