import json
import argparse
from argparse import Namespace
import torch
from torch.utils.data import DataLoader

from util.data import OrbSpinDataset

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
    train_dataset._from_files(args.data["datafiles"])
    train_dataset.save_to_dict(f"data/preprocessed/{args.mode}_{args.size}.pt")
        