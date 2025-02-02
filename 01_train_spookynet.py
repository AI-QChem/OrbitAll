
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

def _get_neighborlists(nats):
    idx = torch.arange(nats, dtype=torch.int64)
    idx_i = idx.view(-1, 1).expand(-1, nats).reshape(-1)
    idx_j = idx.view(1, -1).expand(nats, -1).reshape(-1)
    # exclude self-interactions
    idx_i_res = idx_i[idx_i != idx_j]
    idx_j_res = idx_j[idx_i != idx_j]
    return idx_i_res, idx_j_res

def spookynet_collate(features):
    nmol = len(features)
    head = 0
    for i in range(nmol):
        nat = features[i].nats
        batch_seg_mol = torch.tensor(
            [i for _ in range(nat)],
            dtype=torch.int64
        )
        if i == 0:
            z = features[i].z
            charge = features[i].charge
            spin = features[i].spin
            pos = features[i].pos
            idx_i = features[i].idx_i
            idx_j = features[i].idx_j
            label = features[i].label
            batch_seg = batch_seg_mol
        else:
            z = torch.cat([z, features[i].z])
            charge = torch.cat([charge, features[i].charge])
            spin = torch.cat([spin, features[i].spin])
            pos = torch.cat([pos, features[i].pos])
            idx_i = torch.cat([idx_i, features[i].idx_i + head])
            idx_j = torch.cat([idx_j, features[i].idx_j + head])
            label = torch.cat([label, features[i].label])
            batch_seg = torch.cat([batch_seg, batch_seg_mol])
        head += nat
    return MolFeature(
        z=z, charge=charge, spin=spin, pos=pos,
        label=label, idx_i=idx_i, idx_j=idx_j, batch_seg=batch_seg
    )
    
def postprocess_dataset_spookynet(dataset):
    for data in dataset:
        idx_i, idx_j = _get_neighborlists(data.nats)
        data.idx_i = idx_i
        data.idx_j = idx_j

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
        loss_type=args.loss_type,
        in_unit=args.output_unit,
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
    
    train_dataset = MolDataset(args.train_dataset)
    val_dataset = MolDataset(args.val_dataset)
    val_datasets = [
        val_dataset,
    ]
    
    if args.distributed:
        sampler_train = torch.utils.data.DistributedSampler(
            train_dataset,
            num_replicas=get_world_size(),
            rank=get_rank(),
            shuffle=True
        )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        collate_fn=spookynet_collate,
        shuffle=True if not args.distributed else False,
        sampler=sampler_train if args.distributed else None,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True
    )
    # TODO: Split into subsets
    val_loaders = [
        DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            collate_fn=spookynet_collate,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
            drop_last=False
        ) for val_dataset in val_datasets
    ]
    
    if args.show_tqdm and is_main_process():
        train_loader = tqdm(train_loader)
        val_loaders = [tqdm(val_loader) for val_loader in val_loaders]
        test_loaders = [tqdm(test_loader) for test_loader in test_loaders]
    
    logger.log("Train size: ", len(train_loader.dataset))
    for val_loader in val_loaders:
        logger.log("{} val size: {}".format(val_loader.dataset.name, len(val_loader.dataset)))
    
    
    """ Train """
    # 4. Train
    
    if args.elementwise_shift or args.charge_shift or args.normalize_label:
        trainer.fit_shifts(train_dataset)
        trainer.load_shifts()
    if args.distributed:
        trainer.distribute(args.local_rank)
        
    trainer.to(device)
    start_epoch = trainer.epoch
    validation_frequency = 1000
    validation_loss_min = float('inf')
    n_training_steps = 0
    break_flag = False
    for epoch in range(start_epoch, args.optim["lr_scheduler"]["max_epoch"]):
        t1 = default_timer()
        
        logger.update_epoch(epoch)
        
        trainer.model.train()
        train_loss = 0
        train_mae = 0
        for batch in train_loader:
            trainer.optimizer.zero_grad()
            
            batch = batch.to(device)
            y = batch.get_label()
            pred = trainer.model(batch)
            
            loss = trainer.loss_fn(y, pred)
            loss.backward()
            trainer.optimizer.step()
            with torch.no_grad():
                mae = trainer.mae_fn(y, pred)
            
            train_loss += loss.detach().cpu().item()
            train_mae += mae.detach().cpu().item()
            batch.detach()
            pred.detach()
            
            n_training_steps += 1
            if n_training_steps % validation_frequency == 0:
                val_loss_total = 0
                val_mae_total = 0
                val_size = 0
                for val_loader in val_loaders:
                    val_loss, val_mae = trainer.evaluate(val_loader)
                    logger.log_result(
                        val_loader.dataset.name,
                        val_loss,
                        mae=val_mae / len(val_loader.dataset),
                    )
                    val_loss_total += val_loss
                    val_mae_total += val_mae
                    val_size += len(val_loader.dataset)
                if len(val_loaders) > 1:
                    logger.log_result(
                        "validation_all",
                        val_loss_total,
                        mae=val_mae_total / val_size,
                    )
                if val_loss_total < validation_loss_min:
                    validation_loss_min = val_loss_total
                    trainer.save_checkpoint(args.save_dir)
                    # The training time can be underestimated. Needs fixing later.
                trainer.scheduler.step(val_loss_total)
            
                if trainer.optimizer.param_groups[0]['lr'] < 1e-5:
                    break_flag = True
                    break
            
            if break_flag:
                break
        
        if break_flag:
            break
            
        trainer.epoch += 1
        
        logger.log_result(
            train_loader.dataset.name,
            train_loss / len(train_loader.dataset),
            mae=train_mae / len(train_loader.dataset),
        )
        
        t2 = default_timer()
        trainer.training_time += t2 - t1
        
        logger.log("Step Time: {:.3f}\n".format(t2 - t1))
    
    """ Test Model """
    # 4. Test model
    test_dataset = MolDataset(args.test_dataset)
    test_datasets = [
        test_dataset,
    ]
    test_loaders = [
        DataLoader(
            test_dataset,
            batch_size=args.batch_size,
            collate_fn=spookynet_collate,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
            drop_last=False
        ) for test_dataset in test_datasets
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
    
    
