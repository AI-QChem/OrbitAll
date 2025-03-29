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
    parser.add_argument("--normalize-label", type=str2bool, default=None)
    parser.add_argument("--delta-learning", type=str2bool, default=None)
    
    parser.add_argument("--distributed", type=str2bool, default=None)
    parser.add_argument("--local-rank", type=int, default=None)
    parser.add_argument("--world-size", type=int, default=None)
    # data
    parser.add_argument("--train-size", type=int, default=None)
    parser.add_argument("--val-size", type=int, default=None)
    parser.add_argument("--test-size", type=int, default=None)

    parser.add_argument("--wandb-project", type=str, default=None)
    
    args = parser.parse_args()
    
    if args.config_file is not None:
        config = json.load(open(args.config_file, "r"))
        for k, v in config.items():
            if (hasattr(args, k) and getattr(args, k) is None) or (not hasattr(args, k)):
                setattr(args, k, v)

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
            
    if args.save_dir is None:
        raise ValueError("save_dir is not set")
    if args.train_size:
        args.data["train_size"] = args.train_size
    if args.val_size:
        args.data["val_size"] = args.val_size
    if args.test_size:
        args.data["test_size"] = args.test_size

    # Naming modifications
    old_run_name = args.run_name
    args.run_name += "_delta" if args.delta_learning == True else "_direct"
    args.save_dir = args.save_dir.replace(old_run_name, args.run_name)
    args.checkpoint_dir = args.checkpoint_dir.replace(old_run_name, args.run_name)

    return args
