"""
Basic training script.
"""
import os.path
import gc

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from orbitall.util.data import (
    MolDataset, 
    OrbitAllDataset, 
    SpookyNetDataset, 
    AtomCountBatchSampler,
    get_dataloader,
)
from orbitall.util.utilities import (
    TrainLogger,
    get_unit_conversion,
    count_params,
    get_world_size,
    get_rank,
    is_main_process,
)

from orbitall.util.trainer import MolTrainer
from orbitall.util.config import setup_args
from orbitall.util.models import get_model

PROJECT_NAME = "PROJECT"
ENTITY_NAME = "ENTITY"

def main(override_load_checkpoint=False):
    
    """ Parse Arguments & Load Config """
    # 1. Parse arguments & load config

    args = setup_args()

    if args.load_checkpoint == True and override_load_checkpoint == True:
        args.load_checkpoint = False

    if os.path.exists(os.path.join(args.save_dir, "done")):
        print(f"\n Training already done for train_size {args.data['train_size']}. Skipping. \n")
        return
        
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
        f_in_unit=args.data["output_forces_unit"] if args.forces else None,
        f_out_units=args.f_mae_disp_units if args.forces else None,
        quiet=(not is_main_process()),
    )

    logger.log("="*5 + "CONFIG" + "="*5 + "\n")
    for key, value in vars(args).items():
        logger.log(f"{key}: {value}")

    
    if args.distributed:
        torch.cuda.set_device(args.local_rank)
        torch.distributed.init_process_group(backend="nccl", init_method="env://")
        args.world_size = torch.distributed.get_world_size()
        device = torch.device(f"cuda:{args.local_rank}")
    else:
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
        load_file=True,
        delta_learning=args.delta_learning,
        delta_forces=args.delta_forces
    )

    validate = True if "val_datafiles" in args.data else False
    if validate:
        val_dataset = DatasetClass(
            args,
            mode="val",
            name="val",
            load_file=True,
            delta_learning=args.delta_learning,
            delta_forces=args.delta_forces
        )
        if "subsets" in args.data:
            if args.solvents is not None:
                solvent_idxs = {solvent: i for i, solvent in enumerate(args.solvents)}
            subsets = []
            for subset in args.data["subsets"]:
                solvent_subset = False
                if "solvent" in subset:
                    solvent_subset = True
                    solvent_idx = solvent_idxs[subset["solvent"]]
                subset_dset = val_dataset.get_subset(
                    lambda x: x.spin == subset["spin"] and x.charge == subset["charge"] and (x.solvent[0] == solvent_idx if solvent_subset else True),
                    name="val_" + subset["name"]
                )
                subsets.append(subset_dset)
            val_datasets = [dset for dset in subsets if len(dset) > 0]
        else:
            val_datasets = [val_dataset]
    
    train_loader = get_dataloader(train_dataset, args, mode="train")
    if validate:
        val_loaders = [
            get_dataloader(dset, args, mode="val")
            for dset in val_datasets if len(dset) > 0
        ]
    
    # if args.show_tqdm and is_main_process():
    #     train_loader = tqdm(train_loader)
    #     val_loaders = [tqdm(val_loader) for val_loader in val_loaders]
    
    logger.log("\nTrain size: ", len(train_loader.dataset))
    if validate:
        for val_loader in val_loaders:
            logger.log("{} val size: {}".format(val_loader.dataset.name, len(val_loader.dataset)))
    logger.log("\n"+"="*5 + "TRAINING" + "="*5 + "\n")
    
    """ Train """
    # 4. Train
    
    if args.fit_shifts and args.load_linear_prefit:
        raise ValueError("fit_shifts and load_linear_prefit cannot be used together")
    elif args.fit_shifts:
        assert args.elementwise_shift or args.charge_shift, "fit_shifts requires elementwise_shift or charge_shift"
        if not args.new_shifts and (args.load_pretrained or args.load_checkpoint and os.path.exists(args.checkpoint_dir)):
            logger.log("\n Not fitting or loading shifts as it is handled in the model\n")
        else:
            logger.log("\n Fitting shifts \n")
            trainer.fit_shifts(train_dataset)
            trainer.load_shifts()
    elif args.load_linear_prefit:
        logger.log("\n Loading linear prefit shifts \n")
        trainer.load_shifts(args.linear_prefit_dir)
    else:
        logger.log("\n Not fitting shifts \n")
    
    trainer.register_loader(train_loader, mode="train")
    if validate:
        for val_loader in val_loaders:
            trainer.register_loader(val_loader, mode="val")
    
    trainer.to(device) 
    if args.distributed:
        trainer.distribute(args.local_rank)
    trainer.fit(log=is_main_process())

    if trainer.retrain_due_to_nan_loss:
        del model, trainer, train_dataset, val_dataset
        torch.cuda.empty_cache()
        gc.collect()

        main(override_load_checkpoint=True)
        return

    """ Test """
    # 5. Test
    if not is_main_process():
        return

    del train_dataset, val_dataset
    test = True if "test_datafiles" in args.data else False
    if test:
        test_dataset = DatasetClass(
            args,
            mode="test",
            name="test",
            load_file=True,
            delta_learning=args.delta_learning,
            delta_forces=args.delta_forces
        )
        if "subsets" in args.data:
            subsets = []
            for subset in args.data["subsets"]:
                solvent_subset = False
                if "solvent" in subset:
                    solvent_subset = True
                    solvent_idx = solvent_idxs[subset["solvent"]]
                subset_dset = test_dataset.get_subset(
                    lambda x: x.spin == subset["spin"] and x.charge == subset["charge"] and (x.solvent[0] == solvent_idx if solvent_subset else True),
                    name="test_" + subset["name"]
                )
                subsets.append(subset_dset)
            test_datasets = [dset for dset in subsets if len(dset) > 0]
        else:
            test_datasets = [test_dataset]
        
        test_loaders = [
            get_dataloader(dset, args, mode="test")
            for dset in test_datasets if len(dset) > 0
        ]
        for test_loader in test_loaders:
            trainer.register_loader(test_loader, mode="test")

        inference_model_path = os.path.join(args.save_dir, "best_model.pth")
        if not os.path.exists(inference_model_path):
            inference_model_path = os.path.join(args.save_dir, "checkpoint.pth")
        best_model = torch.load(inference_model_path, map_location=device)
        trainer.to("cpu")
        trainer.model.load_state_dict(best_model["model_state_dict"])
        trainer.to(device)
        logger.log("\nBest Model Test Result:")
        trainer.evaluate_multiple_loaders(test_loaders, trainer.test_metrics, mode="test")

    if args.use_wandb and not args.debug and is_main_process():
        logger.wandb_run.log({
            "final_model_n_params": trainer.n_params,
            "final_model_training_time": trainer.training_time,
        })
    
    with open(os.path.join(args.save_dir, "done"), "w") as f:
        f.write("done")
        
if __name__ == "__main__":
    main()