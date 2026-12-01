"""
Basic training script.
"""
import os.path
import gc

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from tqdm import tqdm

from orbitall.util.utilities import (
    TrainLogger,
    get_unit_conversion,
    count_params,
    get_world_size,
    get_rank,
    is_main_process,
)
from orbitall.util.stream import OrbitAllShardStream

from orbitall.util.trainer import MolTrainer
from orbitall.util.config import setup_args
from orbitall.util.models import get_model

PROJECT_NAME = "PROJECT"
ENTITY_NAME = "ENTITY"

def main():
    
    """ Parse Arguments & Load Config """
    # 1. Parse arguments & load config

    args = setup_args()

    if os.path.exists(os.path.join(args.save_dir, "done")):
        print(f"\n Training already done for train_size {args.data['train_size']}. Skipping. \n")
        return
        
    if args.save_dir is None:
        raise ValueError("save_dir is not set")
    os.makedirs(args.save_dir, exist_ok=True)
    

    
    if args.distributed:
        assert "RANK" in os.environ, "RANK is not set"
        assert "WORLD_SIZE" in os.environ, "WORLD_SIZE is not set"
        assert "LOCAL_RANK" in os.environ, "LOCAL_RANK is not set"
        args.distributed = True
        args.local_rank = int(os.environ["LOCAL_RANK"])
        args.rank = int(os.environ["RANK"])
        args.world_size = int(os.environ["WORLD_SIZE"])
        torch.cuda.set_device(args.local_rank)
        device = torch.device(f"cuda:{args.local_rank}")
        dist.init_process_group(
            backend="nccl",
            init_method="env://",
            world_size=args.world_size,
            rank=args.rank,
            device_id=args.local_rank
        )
    else:
        if "RANK" in os.environ or "WORLD_SIZE" in os.environ or "LOCAL_RANK" in os.environ:
            print("Warning: RANK, WORLD_SIZE, or LOCAL_RANK is set in the environment.")
            print("You are not running in distributed mode. Please set distributed=True if you want to use distributed training.")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    logger = TrainLogger(
        __name__,
        debug=args.debug,
        use_wandb=args.use_wandb,
        entity_name=ENTITY_NAME,
        project_name=PROJECT_NAME if args.wandb_project is None else args.wandb_project,
        run_name=args.run_name,
        log_path=os.path.join(args.save_dir, "train.log"),
        wandb_config=args,
        loss_type=args.optim["loss_type"],
        in_unit=args.data["output_unit"],
        out_units=args.mae_disp_units,
        f_in_unit=args.data["output_forces_unit"] if args.forces else None,
        f_out_units=args.f_mae_disp_units if args.forces else None,
        quiet=(not is_main_process()),
    )

    logger.log("="*5 + "CONFIG" + "="*5 + "\n")
    for key, value in vars(args).items():
        logger.log(f"{key}: {value}")
    logger.log("\nDevice:", device)
    
    """ Create Model & Metric """
    # 2. Create model & Metric
    
    model = get_model(args)
    logger.log("Model Parameters:", count_params(model))
    trainer = MolTrainer(model, args, logger=logger)
    print(f"[rank {dist.get_rank()}] params before distribute: {sum(p.numel() for p in trainer.model.parameters())}")
    print(f"[rank {dist.get_rank()}] model device: {next(trainer.model.parameters()).device}")
    
    """ Load Datset """
    # 3. Load dataset

    train_stream = OrbitAllShardStream(
        args,
        mode="train",
        name="train",
        drop_last=True
    )

    validate = True if "val_shard_root" in args.data else False
    if validate:
        val_stream = OrbitAllShardStream(
            args,
            mode="val",
            name="val",
            drop_last=False
        )
    
    train_loader = DataLoader(
        train_stream,
        batch_size=None,
        num_workers=8,
        pin_memory=True,
    )
    if validate:
        val_loader = DataLoader(
            val_stream,
            batch_size=None,
            num_workers=8,
            pin_memory=True,
        )
    
    logger.log("\n"+"="*5 + "TRAINING" + "="*5 + "\n")
    
    """ Train """
    # 4. Train
    
    if args.fit_shifts and args.load_linear_prefit:
        raise ValueError("fit_shifts and load_linear_prefit cannot be used together")
    elif args.fit_shifts:
        assert args.elementwise_shift or args.charge_shift, "fit_shifts requires elementwise_shift or charge_shift"
        if args.load_pretrained or args.load_checkpoint and os.path.exists(args.checkpoint_dir):
            logger.log("\n Not fitting or loading shifts as it is handled in the model\n")
        else:
            logger.log("\n Fitting shifts \n")
            trainer.fit_shifts(train_stream)
            trainer.load_shifts()
    elif args.load_linear_prefit:
        logger.log("\n Loading linear prefit shifts \n")
        trainer.load_shifts(args.linear_prefit_dir)
    else:
        logger.log("\n Not fitting shifts \n")
    
    trainer.register_loader(train_loader, mode="train")
    if validate:
        trainer.register_loader(val_loader, mode="val")
    
    trainer.to(device)
    if args.distributed:
        trainer.distribute(args.local_rank)
    print(f"[rank {dist.get_rank()}] params after distribute: {sum(p.numel() for p in trainer.model.parameters())}")
    print(f"[rank {dist.get_rank()}] model device: {next(trainer.model.parameters()).device}")
    
    trainer.fit(log=is_main_process())

    if args.use_wandb and not args.debug and is_main_process():
        logger.wandb_run.log({
            "final_model_n_params": trainer.n_params,
            "final_model_training_time": trainer.training_time,
        })
    
    with open(os.path.join(args.save_dir, "done"), "w") as f:
        f.write("done")
        
if __name__ == "__main__":
    main()