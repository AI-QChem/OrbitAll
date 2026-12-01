import os
import argparse
import json

def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')

def setup_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-file", type=str, default=None)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--save-dir", type=str, default=None)
    parser.add_argument("--load-checkpoint", type=str2bool, default=None)
    parser.add_argument("--checkpoint-dir", type=str, default=None)
    parser.add_argument("--load-pretrained", type=str2bool, default=None)
    parser.add_argument("--load-linear-prefit", type=str2bool, default=None)
    parser.add_argument("--pretrained-dir", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use-wandb", type=str2bool, default=None)
    parser.add_argument("--show-tqdm", type=str2bool, default=None)
    
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--forces", type=str2bool, default=None)
    parser.add_argument("--openshell", type=str2bool, default=None)
    parser.add_argument("--debug", type=str2bool, default=None)
    parser.add_argument("--charge-shift", type=str2bool, default=None)
    parser.add_argument("--elementwise-shift", type=str2bool, default=None)
    parser.add_argument("--fit-shifts", type=str2bool, default=None)
    parser.add_argument("--new-shifts", type=str2bool, default=None)
    parser.add_argument("--normalize-label", type=str2bool, default=None)
    parser.add_argument("--delta-learning", type=str2bool, default=None)
    parser.add_argument("--delta-forces", type=str2bool, default=None)
    parser.add_argument("--enable-amp", type=str2bool, default=None)
    parser.add_argument("--amp-level", type=str, default=None)
    parser.add_argument("--train-shard-root", type=str, default=None)
    parser.add_argument("--val-shard-root", type=str, default=None)
    parser.add_argument("--test-shard-root", type=str, default=None)
    
    parser.add_argument("--distributed", type=str2bool, default=None)
    parser.add_argument("--local-rank", type=int, default=int(os.getenv("LOCAL_RANK", 0)))
    parser.add_argument("--world-size", type=int, default=None)
    # data
    parser.add_argument("--train-size", type=int, default=None)
    parser.add_argument("--val-size", type=int, default=None)
    parser.add_argument("--test-size", type=int, default=None)
    parser.add_argument("--max-lr", type=float, default=None)

    parser.add_argument("--wandb-project", type=str, default=None)

    # finetuning
    parser.add_argument("--swa", type=str2bool, default=None)
    parser.add_argument("--freeze-f", type=int, default=None)
    parser.add_argument("--freeze-embedding", type=str2bool, default=None)
    
    args = parser.parse_args()
    
    if args.config_file is not None:
        config = json.load(open(args.config_file, "r"))
        for k, v in config.items():
            if (hasattr(args, k) and getattr(args, k) is None) or (not hasattr(args, k)):
                setattr(args, k, v)
                
    if not hasattr(args, "mae_disp_units"):
        args.mae_disp_units = ["mhartree", "meV", "kcal/mol"]
    if not hasattr(args, "f_mae_disp_units"):
        args.f_mae_disp_units = ["mhartree/bohr", "meV/angstrom"]

    if args.model is not None:
        args.model["freeze_shifts"] = False
        if args.elementwise_shift is not None:
            args.model["elementwise_shift"] = args.elementwise_shift
        if args.charge_shift is not None:
            args.model["charge_shift"] = args.charge_shift
        if args.freeze_shifts is not None:
            args.model["freeze_shifts"] = args.freeze_shifts
        if args.normalize_label is not None:
            args.model["normalize_label"] = args.normalize_label
        if args.new_shifts is not None:
            args.model["new_shifts"] = args.new_shifts
        if hasattr(args, "solvents") and args.solvents is not None:
            args.model["solvents"] = args.solvents
        else:
            args.solvents = None
            args.model["solvents"] = None

    if hasattr(args, "optim") and "optimizer" in args.optim and args.max_lr is not None:
        args.optim["optimizer"]["lr"] = args.max_lr
            
    if args.save_dir is None:
        raise ValueError("save_dir is not set")
    if args.train_size:
        args.data["train_size"] = args.train_size
    if args.val_size:
        args.data["val_size"] = args.val_size
    if args.test_size:
        args.data["test_size"] = args.test_size
    if args.train_shard_root:
        args.data["train_shard_root"] = args.train_shard_root
    if args.val_shard_root:
        args.data["val_shard_root"] = args.val_shard_root
    if args.test_shard_root:
        args.data["test_shard_root"] = args.test_shard_root

    # Naming modifications
    old_run_name = args.run_name
    args.run_name += "_delta" if args.delta_learning == True else "_direct"
    args.save_dir = args.save_dir.replace(old_run_name, args.run_name)
    args.checkpoint_dir = args.checkpoint_dir.replace(old_run_name, args.run_name)
    return args
