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
        label=label.unsqueeze(-1), idx_i=idx_i, idx_j=idx_j, batch_seg=batch_seg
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
    postprocess_dataset_spookynet(train_dataset)
    postprocess_dataset_spookynet(val_dataset)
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
        collate_fn=spookynet_collate,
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
            collate_fn=spookynet_collate,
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
    postprocess_dataset_spookynet(test_dataset)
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
            collate_fn=spookynet_collate,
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