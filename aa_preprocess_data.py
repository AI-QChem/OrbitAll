import json
import argparse
import torch
import h5py
import numpy as np

from util.data import OrbSpinDataset, MolFeature
from util.utilities import get_unit_conversion

def _from_hdf5s(file_paths, dset, size):
    files = []
    for file_path in file_paths:
        files.append(h5py.File(file_path, "r"))
        
    samples = []
    for i, file in enumerate(files):
        if dset.mode in file.keys():
            mol_ids = file[dset.mode].keys()
            for mol in mol_ids:
                geo_ids = file[dset.mode][mol].keys()
                for geo in geo_ids:
                    samples.append((i, mol, geo))
    
    np.random.shuffle(samples)
    samples = samples[:size]
    
    pos_scale = get_unit_conversion("bohr", dset.geom_unit)
    label_scale = get_unit_conversion(dset.label_unit, dset.output_unit)
    
    new_feats = []
    
    for i, mol, geo in samples:
        feat = files[i][dset.mode][mol][geo]
        feat_2body = torch.stack(
            [
                torch.from_numpy(
                    feat[f"2body/{M}"][()].copy(),
                )
                for M in dset.config["two_body_features"]
            ],
            dim=-1,
        )
        molfeat = MolFeature(
            name=f"{mol}_{geo}",
            z=torch.LongTensor(feat["atomic_numbers"][()]),
            pos=torch.DoubleTensor(feat["geometry_bohr"][()]) * pos_scale,
            charge=torch.DoubleTensor([feat["charge"][()]]) if "charge" in feat else torch.DoubleTensor([0]),
            spin=torch.DoubleTensor([feat["net_spin"][()]]) if "net_spin" in feat else torch.DoubleTensor([0]),
            label=torch.DoubleTensor([feat[dset.config["label"]][()]]) * label_scale,
            symbols=[dset.sym_dict[z] for z in feat["atomic_numbers"][()]],
            feat_2body=feat_2body,
        )
        try:
            dset.graphgen(molfeat, low_memory=False)
        except RuntimeError:
            mol = mol
            geo = geo
            raise f"Failed to load graph. mol: {mol}, geo: {geo}"

        new_feats.append(molfeat)
    
    for file in files:
        file.close()

    return new_feats

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-file", type=str, default=None)
    parser.add_argument("--mode", type=str, default="train")
    parser.add_argument("--size", type=int, default=0)
    
    args = parser.parse_args()
    
    config = json.load(open(args.config_file, "r"))
    for k, v in config.items():
        if not hasattr(args, k):
            setattr(args, k, v)

    train_dataset = OrbSpinDataset(
        args.data,
        mode=args.mode,
        name=args.mode,
        load_file=False
    )
    
    new_feats = []
    for datafile in args.data["datafiles"]:
        new_feats += _from_hdf5s([datafile], train_dataset, args.size)
    
    np.random.shuffle(new_feats)
    
    new_feats = [f.to_dict() for f in new_feats]
    save = {
        "features": new_feats,
        "geom_unit": args.data["geom_unit"],
        "output_unit": args.data["output_unit"],
    }
    torch.save(save, f"data/preprocessed/{args.mode}_{args.size}_each.pt")
    