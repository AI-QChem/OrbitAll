"""
Creating 2body features example script.

To run this script, you need to install tblite.
Please follow the instruction in the main branch `README.md` file.
"""

import h5py
from tqdm import tqdm
from xtb import generate_xtb_features

if __name__ == "__main__":
    f_h5 = h5py.File("qmspin_compacter.hdf5", "r+")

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
                
                result = generate_xtb_features(
                    numbers,
                    coords, # bohr
                    option="GFN1-xTB",
                    charge=charge,
                    uhf=spin,
                    cutoff=1e-12,
                    spin_pol=True,
                    get_energy=True
                )
                
                two_body = feats.require_group("2body")
                for mat in ["F_a", "F_b", "P_a", "P_b", "S", "H"]:
                    two_body.create_dataset(mat, data=result[mat])
                feats.create_dataset("energy_xtb_Ha", data=result["energy"])
    
    f_h5.close()
    print("All done!")