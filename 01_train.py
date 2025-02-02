"""
Basic training script.
"""

import os
import os.path

import torch
from torch.utils.data import DataLoader
from timeit import default_timer
from tqdm import tqdm
import wandb

import numpy as np
from sklearn.linear_model import LinearRegression

from util.data import MolDataset, MolFeature
from util.utilities import (
    TrainLogger,
    get_unit_conversion,
    count_params,
    get_world_size,
    get_rank,
    is_main_process,
    Normalizer,
)

from util.trainer import MolTrainer
from util.config import setup_args
from util.models import get_model

PROJECT_NAME = "orbspin_baseline"

def main():
    
    """ Parse Arguments & Load Config """
    # 1. Parse arguments & load config

    args = setup_args()
    
    if args.use_wandb:
        wandb_run = wandb.init(
            project=PROJECT_NAME,
            name=args.run_name,
            config=args,
        )

    if args.mae_disp_units is None:
        args.mae_disp_units = ["eV"]
    logger = TrainLogger(
        __name__,
        debug=args.debug,
        use_wandb=args.use_wandb,
        wandb_run=wandb_run if args.use_wandb else None,
        loss_type=args.optim["loss_type"],
        in_unit=args.data["output_unit"],
        out_units=args.mae_disp_units,
    )
    
    if args.save_dir is None:
        raise ValueError("save_dir is not set")
    
    if args.distributed:
        torch.cuda.set_device(args.local_rank)
        torch.distributed.init_process_group(backend="nccl", init_method="env://")
        args.world_size = torch.distributed.get_world_size()
        device = torch.device(f"cuda:{args.local_rank}")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.log("Device:", device)
    
    """ Create Model & Metric """
    # 2. Create model & Metric
    
    model = get_model(args)
    logger.log("Model Parameters:", count_params(model))
    trainer = MolTrainer(model, args)
    
    """ Load Datset """
    # 3. Load dataset
    
    train_dataset = MolDataset(args.data, mode="train")
    val_dataset = MolDataset(args.data, mode="val")
    if "subsets" in args.data:
        val_datasets = [
            val_dataset.get_subset(
                lambda x: x.spin == subset["spin"] and x.charge == subset["charge"],
                name=f"val_{subset["name"]}"
            ) for subset in args.data["subsets"]
        ]
    else:
        val_datasets = [val_dataset]
    
    if args.distributed:
        sampler_train = torch.utils.data.DistributedSampler(
            train_dataset,
            num_replicas=get_world_size(),
            rank=get_rank(),
            shuffle=True
        )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.data["batch_size"],
        collate_fn=train_dataset.batcher,
        shuffle=True if not args.distributed else False,
        sampler=sampler_train if args.distributed else None,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True
    )
    # TODO: Split into subsets
    val_loaders = [
        DataLoader(
            dset,
            batch_size=args.data["batch_size"],
            collate_fn=dset.batcher,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
            drop_last=False
        ) for dset in val_datasets
    ]
    
    if args.show_tqdm and is_main_process():
        train_loader = tqdm(train_loader)
        val_loaders = [tqdm(val_loader) for val_loader in val_loaders]
    
    logger.log("Train size: ", len(train_loader.dataset))
    for val_loader in val_loaders:
        logger.log("{} val size: {}".format(val_loader.dataset.name, len(val_loader.dataset)))
    
    
    """ Train """
    # 4. Train
    
    if args.elementwise_shift or args.charge_shift:
        trainer.fit_shifts(train_dataset)
        trainer.load_shifts()
    if args.distributed:
        trainer.distribute(args.local_rank)
    
    min_val_loss = float("inf")
    trainer.to(device)
    start_epoch = trainer.epoch 
    for epoch in range(start_epoch, args.optim["lr_scheduler"]["max_epoch"]):
        t1 = default_timer()
        
        logger.update_epoch(epoch)
        train_loss, train_mae = trainer.train_epoch(train_loader)
        logger.log_result(
            train_loader.dataset.name,
            train_loss / len(train_loader.dataset),
            mae=train_mae / len(train_loader.dataset),
        )
        
        val_loss_total = 0
        val_mae_total = 0
        val_size = 0
        for val_loader in val_loaders:
            val_loss, val_mae = trainer.evaluate(val_loader)
            logger.log_result(
                val_loader.dataset.name,
                val_loss / len(val_loader.dataset),
                mae=val_mae / len(val_loader.dataset),
            )
            val_loss_total += val_loss
            val_mae_total += val_mae
            val_size += len(val_loader.dataset)
        if len(val_loaders) > 1:
            logger.log_result(
                "validation_all",
                val_loss_total / val_size,
                mae=val_mae_total / val_size,
            )
        
        trainer.scheduler.step(epoch)
        
        t2 = default_timer()
        trainer.training_time += t2 - t1
        
        if val_loss_total < min_val_loss:
            min_val_loss = val_loss_total
            trainer.save_checkpoint(args.save_dir)
        
        logger.log("Step Time: {:.3f}\n".format(t2 - t1))
        
    
    """ Test Model """
    # 4. Test model
    test_dataset = MolDataset(args.data, mode="test")
    if "subsets" in args.data:
        test_datasets = [
            test_dataset.get_subset(lambda x: x.spin == s and x.charge == q)
            for s, q in args.data["subsets"]
        ]
    else:
        test_datasets = [test_dataset]
    test_loaders = [
        DataLoader(
            dset,
            batch_size=args.data["batch_size"],
            collate_fn=dset.batcher,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
            drop_last=False
        ) for dset in test_datasets
    ]
    
    model.cpu()
    checkpoint = torch.load(os.path.join(args.save_dir, "checkpoint.pth"))
    model.load_state_dict(checkpoint["model_state_dict"], strict=False)
    model.to(device)
    
    logger.log("\nBest Model Test Result:")
    test_loss_total = 0
    test_mae_total = 0
    test_size = 0
    for test_loader in test_loaders:
        test_loss, test_mae = trainer.evaluate(test_loader, show_tqdm=args.show_tqdm)
        logger.log_result(
            test_loader.dataset.name,
            test_loss / len(test_loader.dataset),
            mae=test_mae / len(test_loader.dataset),
        )
        test_loss_total += test_loss
        test_mae_total += test_mae
        test_size += len(test_loader.dataset)
    if len(test_loaders) > 1:
        logger.log_result(
            "test_all",
            test_loss_total / test_size,
            mae=test_mae_total / test_size,
        )
    
    
