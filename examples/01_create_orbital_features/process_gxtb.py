import argparse
import h5py
import json
from tqdm import tqdm
import numpy as np

from orbitall.models.orbitall.config import AOConfig, _build_gxtb_shells_map
from orbitall.interface.gxtb import GxTBInterface

GXTB_CONFIG_FILE = "gxtb_config.json"
ALL_SOLVENTS = ("vacuum", "water", "methanol", "toluene")

def setup_config(config_file: str):
    config = json.load(open(config_file))
    model_config = config["model"]
    data_config = config["data"]
    model_config.pop("name")
    out_config = AOConfig(**model_config)
    out_config.output_unit = data_config["output_unit"]
    out_config.output_force_unit = data_config["output_forces_unit"]
    out_config.max_neighbors = data_config["max_neighbors"]
    out_config.edge_padding_size = data_config["edge_padding_size"]
    return out_config

def parse_args():
    p = argparse.ArgumentParser(
        description="Add g-xTB (GBE implicit solvation) energies, forces and two-body QMM features to a "
                    "T1x-Solv-style HDF5 file IN PLACE. Work on a copy of the dataset.")
    p.add_argument("--hdf5", required=True, help="HDF5 file to modify in place (e.g. a copy of t1x_solv.h5).")
    p.add_argument("--config", default=GXTB_CONFIG_FILE)
    p.add_argument("--solvents", nargs="+", default=list(ALL_SOLVENTS),
                   help="Only process entries whose 'solvent' is in this list (default: all four).")
    p.add_argument("--keep-failed", action="store_true",
                   help="Keep entries whose SCF fails or gives NaN forces (default: delete them, as for the paper).")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    HDF5_FILE = args.hdf5
    config = setup_config(args.config)
    config.shells_map = _build_gxtb_shells_map()
    gxtbv2 = GxTBInterface(
        config=config,
        scratch_dir="scratch",
        mode="default",
        quiet=True
    )

    for solv_method in ["gbe"]:
        f = h5py.File(HDF5_FILE, "r+")
        for comp in f.keys():
            for geo in f[comp].keys():
                feat = f[comp][geo]
                numbers = feat["atomic_numbers"][()]
                positions = feat["geometry_bohr"][()] * 0.529177249
                charge = feat["charge"][()]
                spin = feat["net_spin"][()]
                solvent = feat["solvent"][()].decode("utf-8")
                
                if solvent not in args.solvents:
                    continue
                else:
                    _solvent = solvent
                    _solv_method = solv_method
                
                try:

                    scf_result = gxtbv2._scf(
                        numbers=numbers,
                        positions=positions,
                        charge=charge,
                        uhf=spin,
                        solvent=_solvent,
                        solvation_model=_solv_method,
                        get_energy=True,
                        get_forces=True,
                    ) # mHa and mHa/bohr
                
                except Exception as e:
                    print(f"Error for {comp}/{geo}: {e}")
                    if not args.keep_failed:
                        print(f"Deleting {comp}/{geo}")
                        del f[comp][geo]
                    continue
                
                if np.isnan(scf_result["forces"]).any():
                    print(f"Forces are nan for {comp}/{geo}")
                    if not args.keep_failed:
                        print(f"Deleting {comp}/{geo}")
                        del f[comp][geo]
                    continue
                
                feat.create_dataset(f"{solv_method}_energy_Ha", data=scf_result["energy"] / 1000)
                feat.create_dataset(f"{solv_method}_forces_Ha_bohr", data=scf_result["forces"] / 1000)
                tbdy = feat.create_group("2body")
                for M in config.two_body_features:
                    tbdy.create_dataset(M, data=scf_result[M])
                feat.create_group("contr_coeffs")
                for i, z in enumerate(numbers):
                    contr_coeffs = scf_result["additional_info"]["contr_coeffs"][i].numpy()
                    feat["contr_coeffs"].create_dataset(f"{i}", data=contr_coeffs)
            
            if len(f[comp].keys()) == 0:
                print(f"No data left for {comp}, deleting")
                del f[comp]
        f.close()
            