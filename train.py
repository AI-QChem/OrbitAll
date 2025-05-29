"""
Basic training script.
"""
import os.path
import gc

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from util.data import MolDataset, OrbitAllDataset, SpookyNetDataset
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

PROJECT_NAME = "OrbitAll-Baselines"
ENTITY_NAME = "orbspin"

def main(override_load_checkpoint=False):
    
    """ Parse Arguments & Load Config """
    # 1. Parse arguments & load config

    args = setup_args()

    if args.load_checkpoint == True and override_load_checkpoint == True:
        args.load_checkpoint = False

    if os.path.exists(os.path.join(args.save_dir, "done")):
        print(f"\n Training already done for train_size {args.data['train_size']}. Skipping. \n")
        return

    if args.mae_disp_units is None:
        args.mae_disp_units = ["eV"]
        
    if args.save_dir is None:
        raise ValueError("save_dir is not set")
    os.makedirs(args.save_dir, exist_ok=True)
    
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
    )

    logger.log("="*5 + "CONFIG" + "="*5 + "\n")
    for key, value in vars(args).items():
        logger.log(f"{key}: {value}")

    
    # if args.distributed:
    #     torch.cuda.set_device(args.local_rank)
    #     torch.distributed.init_process_group(backend="nccl", init_method="env://")
    #     args.world_size = torch.distributed.get_world_size()
    #     device = torch.device(f"cuda:{args.local_rank}")
    # else:
    #     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.log("\nDevice:", device)
    
    """ Create Model & Metric """
    # 2. Create model & Metric
    
    model = get_model(args)
    logger.log("Model Parameters:", count_params(model))
    trainer = MolTrainer(model, args, logger=logger)
    
    """ Load Datset """
    # 3. Load dataset
    name_lower = args.model["name"].lower()
    if name_lower == "orbitall":
        DatasetClass = OrbitAllDataset
    elif name_lower == "spookynet":
        DatasetClass = SpookyNetDataset
    else:
        DatasetClass = MolDataset

    train_dataset = DatasetClass(
        args,
        mode="train",
        name="train",
        load_file=True if args.data["train_size"] < 400000 else False,
        delta_learning=args.delta_learning
    )

    if args.data["train_size"] >= 400000: # Load chunks of data
        new_feats = []
        for datafile in args.data["train_datafiles"]:
            new_feats.extend(train_dataset._from_pt(datafile, load_lr_vl=True if args.model["name"] == "OrbSpin" else False))
        train_dataset.features = new_feats
        if args.data.get("prepare_edges", False):
            train_dataset._prepare_edges()
        if args.model["name"] == "SpookyNet":
            train_dataset._postprocess_dataset_spookynet()

    val_dataset = DatasetClass(
        args,
        mode="val",
        name="val",
        load_file=True,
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
    
    # if args.distributed:
    #     sampler_train = torch.utils.data.DistributedSampler(
    #         train_dataset,
    #         num_replicas=get_world_size(),
    #         rank=get_rank(),
    #         shuffle=True
    #     )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.data["batch_size"],
        collate_fn=train_dataset.batcher,
        shuffle=True, # if not args.distributed else False,
        # sampler=sampler_train if args.distributed else None,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True
    )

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
    
    logger.log("\nTrain size: ", len(train_loader.dataset))
    for val_loader in val_loaders:
        logger.log("{} val size: {}".format(val_loader.dataset.name, len(val_loader.dataset)))
    logger.log("\n"+"="*5 + "TRAINING" + "="*5 + "\n")
    
    """ Train """
    # 4. Train
    
    if args.elementwise_shift or args.charge_shift:
        if args.load_pretrained or args.load_checkpoint and os.path.exists(args.checkpoint_dir):
            print("\n Not fitting or loading shifts as it is handled in the model\n")
        else:
            trainer.fit_shifts(train_dataset)
            trainer.load_shifts()
    
    trainer.register_loader(train_loader, mode="train")
    for val_loader in val_loaders:
        trainer.register_loader(val_loader, mode="val")
    
    trainer.to(device) 
    trainer.fit(log=True)

    if trainer.retrain_due_to_nan_loss:
        del model, trainer, train_dataset, val_dataset
        torch.cuda.empty_cache()
        gc.collect()

        main(override_load_checkpoint=True)

    """ Test """
    # 5. Test
    if not is_main_process():
        return

    del train_dataset, val_dataset
    test_dataset = DatasetClass(
        args,
        mode="test",
        name="test",
        load_file=True,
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
            collate_fn=dset.batcher,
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