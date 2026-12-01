"""
Create 2-body orbital features in HDF5 with GFN1-xTB (tblite via GFN1xTBInterface).

Requires: pip install tblite, and orbitall on PYTHONPATH (see repo README).
"""

import argparse

import h5py
import numpy as np
from tqdm import tqdm

from orbitall.models.orbitall.config import AOConfig
from orbitall.interface.gfn1xtb import GFN1xTBInterface, _ANGSTROM_TO_BOHR

TWO_BODY_MATS = ["F_a", "F_b", "P_a", "P_b", "S", "H"]


def make_gfn1_interface(tblite_build_path: str, verbosity: bool = False) -> GFN1xTBInterface:
    config = AOConfig(output_unit="hartree", output_force_unit="hartree/bohr")
    return GFN1xTBInterface(config=config, tblite_build_path=tblite_build_path, verbosity=verbosity)


def compute_xtb_features(
    iface: GFN1xTBInterface,
    numbers,
    coords_bohr,
    charge=None,
    uhf=None,
    cpcm_epsilon=None,
) -> dict:
    """Run SCF; coords_bohr from HDF5, returned matrices match qcore convention."""
    charge = 0 if charge is None else int(charge)
    uhf = 0 if uhf is None else int(uhf)
    positions_angstrom = np.asarray(coords_bohr, dtype=float) / _ANGSTROM_TO_BOHR
    return iface._scf(
        numbers,
        positions_angstrom,
        charge=charge,
        uhf=uhf,
        epsilon_r=cpcm_epsilon,
        get_energy=True,
    )


def write_xtb_features_to_group(feats, result: dict) -> None:
    two_body = feats.require_group("2body")
    for mat in TWO_BODY_MATS:
        if mat in two_body:
            del two_body[mat]
        two_body.create_dataset(mat, data=result[mat])
    if "energy_xtb_Ha" in feats:
        del feats["energy_xtb_Ha"]
    feats.create_dataset("energy_xtb_Ha", data=result["energy"])


def process_hdf5(hdf5_path: str, iface: GFN1xTBInterface) -> None:
    with h5py.File(hdf5_path, "r+") as f_h5:
        for mode in ["train", "val", "test"]:
            print(f"\nProcessing {mode} set...")
            for mol in tqdm(f_h5[mode].keys()):
                for geo in f_h5[mode][mol].keys():
                    feats = f_h5[mode][mol][geo]

                    numbers = feats["atomic_numbers"][()]
                    coords = feats["geometry_bohr"][()]
                    charge = feats["charge"][()] if "charge" in feats else None
                    # Unpaired electrons (= 2S), not spin multiplicity.
                    spin = feats["net_spin"][()] if "net_spin" in feats else None
                    cpcm_epsilon = (
                        feats["cpcm_epsilon"][()] if "cpcm_epsilon" in feats else None
                    )

                    result = compute_xtb_features(
                        iface,
                        numbers,
                        coords,
                        charge=charge,
                        uhf=spin,
                        cpcm_epsilon=cpcm_epsilon,
                    )
                    write_xtb_features_to_group(feats, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--hdf5", type=str, required=True)
    parser.add_argument("--tblite_build_path", type=str, default=None,
                        help="Only needed if tblite was built from source; "
                             "leave unset when tblite is installed via conda/pip.")
    parser.add_argument("--verbose", action="store_true", help="tblite verbosity")
    args = parser.parse_args()

    iface = make_gfn1_interface(tblite_build_path=args.tblite_build_path, verbosity=args.verbose)
    process_hdf5(args.hdf5, iface)
    print("All done!")
