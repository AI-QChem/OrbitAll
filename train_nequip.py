"""
Basic training script.
"""
import os.path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from util.data import MolDataset, MolFeature
from util.utilities import (
    TrainLogger,
    get_unit_conversion,
    count_params,
    get_world_size,
    get_rank,
    is_main_process,
)

from util.trainer import MolTrainer
from util.config import setup_args
from util.models import get_model

PROJECT_NAME = "orbspin-baselines-dbc"
ENTITY_NAME = "orbspin"

def nequip_collate(feats):
        name = [f.name for f in feats]
        z = torch.concat([f.z for f in feats], dim=0)
        pos = torch.concat([f.pos for f in feats], dim=0)
        charge = torch.concat([f.charge for f in feats], dim=0)
        spin = torch.concat([f.spin for f in feats], dim=0)
        label = torch.stack([f.label for f in feats], dim=0)
        batch = torch.concat([torch.ones(len(f.z)) * i for i, f in enumerate(feats)]).long()
        
        edge_index = None
        if feats[0].edge_index is not None:
            head = 0
            edge_index = torch.zeros(2, 0, dtype=torch.int64)
            for f in feats:
                edge_index = torch.cat([edge_index, f.edge_index + head], dim=1)
                head += len(f.z)
        
        batched = MolFeature(
            name=name,
            z=z,
            pos=pos,
            charge=charge,
            spin=spin,
            label=label.double(),
            batch=batch,
            edge_index=edge_index
        )
        batched.batched = True
        return batched

def main():
    
    """ Parse Arguments & Load Config """
    # 1. Parse arguments & load config

    args = setup_args()

    if args.mae_disp_units is None:
        args.mae_disp_units = ["eV"]
    
    logger = TrainLogger(
        __name__,
        debug=args.debug,
        use_wandb=args.use_wandb,
        entity_name=ENTITY_NAME,
        project_name=PROJECT_NAME,
        run_name=args.run_name,
        log_path=os.path.join(args.save_dir, "train.log"),
        wandb_config=args,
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
    trainer = MolTrainer(model, args, logger=logger)
    
    """ Load Datset """
    # 3. Load dataset
    
    train_dataset = MolDataset(
        args.data, mode="train", name="train", load_file=True,
        delta_learning=args.delta_learning
    )
    val_dataset = MolDataset(
        args.data, mode="val", name="val", load_file=True,
        delta_learning=args.delta_learning
    )
    if "subsets" in args.data:
        val_datasets = [
            val_dataset.get_subset(
                lambda x: x.spin == subset["spin"] and x.charge == subset["charge"],
                name="val_" + subset["name"]
            ) for subset in args.data["subsets"]
        ]
        val_datasets = [dset for dset in val_datasets if len(dset) > 0]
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
        collate_fn=nequip_collate,
        shuffle=True if not args.distributed else False,
        sampler=sampler_train if args.distributed else None,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True
    )
    val_loaders = [
        DataLoader(
            dset,
            batch_size=args.data["batch_size"],
            collate_fn=nequip_collate,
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
    
    trainer.register_loader(train_loader, mode="train")
    for val_loader in val_loaders:
        trainer.register_loader(val_loader, mode="val")
    
    trainer.to(device)
    trainer.fit(log=True)

    """ Test """
    # 5. Test
    if not is_main_process():
        return

    del train_dataset, val_dataset
    test_dataset = MolDataset(
        args.data, mode="test", name="test", load_file=True,
        delta_learning=args.delta_learning
    )
    if "subsets" in args.data:
        test_datasets = [
            test_dataset.get_subset(
                lambda x: x.spin == subset["spin"] and x.charge == subset["charge"],
                name="test_" + subset["name"]
            ) for subset in args.data["subsets"]
        ]
        test_datasets = [dset for dset in test_datasets if len(dset) > 0]
    else:
        test_datasets = [test_dataset]
    
    test_loaders = [
        DataLoader(
            dset,
            batch_size=args.data["batch_size"],
            collate_fn=nequip_collate,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
            drop_last=False
        ) for dset in test_datasets
    ]

    inference_model_path = os.path.join(args.save_dir, "best_model.pth")
    if not os.path.exists(inference_model_path):
        inference_model_path = os.path.join(args.save_dir, "checkpoint.pth")
    best_model = torch.load(inference_model_path)
    trainer.to("cpu")
    trainer.model.load_state_dict(best_model["model_state_dict"])
    trainer.to(device)
    logger.log("\nBest Model Test Result:")
    trainer.evaluate_multiple_loaders(test_loaders, mode="test")

    if args.use_wandb and not args.debug and is_main_process():
        logger.wandb_run.log({
            "final_model_n_params": trainer.n_params,
            "final_model_training_time": trainer.training_time,
        })

    with open(os.path.join(args.save_dir, "done"), "w") as f:
        f.write("done")
        
if __name__ == "__main__":
    main()