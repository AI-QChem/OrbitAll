"""
Creating 2body features example script.

To run this script, you need to install tblite.
Please follow the instruction in the main branch `README.md` file.
"""

import h5py
from tqdm import tqdm
from xtb import generate_xtb_features

import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--hdf5", type=str, required=True)
    args = parser.parse_args()
    
    f_h5 = h5py.File(args.hdf5, "r+")

    for mode in ["train", "val", "test"]:
        print(f"\nProcessing {mode} set...")
        for mol in tqdm(f_h5[mode].keys()):
            for geo in f_h5[mode][mol].keys():
                feats = f_h5[mode][mol][geo]
                
                numbers = feats["atomic_numbers"][()]
                coords = feats["geometry_bohr"][()]
                charge = None
                if "charge" in feats:
                    charge = feats["charge"][()]
                spin = None # number of unpaired electrons (=2S), not spin multiplicity or S.
                if "net_spin" in feats:
                    spin = feats["net_spin"][()]
                cpcm_epsilon = None
                if "cpcm_epsilon" in feats:
                    cpcm_epsilon = feats["cpcm_epsilon"][()]
                
                result = generate_xtb_features(
                    numbers,
                    coords, # bohr
                    option="GFN1-xTB",
                    charge=charge,
                    uhf=spin,
                    cpcm_epsilon=cpcm_epsilon,
                    cutoff=1e-12,
                    spin_pol=True,
                    get_energy=True,
                )
                
                two_body = feats.require_group("2body")
                for mat in ["F_a", "F_b", "P_a", "P_b", "S", "H"]:
                    two_body.create_dataset(mat, data=result[mat])
                feats.create_dataset("energy_xtb_Ha", data=result["energy"])
    
    f_h5.close()
    print("All done!")