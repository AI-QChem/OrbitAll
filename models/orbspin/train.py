import argparse
import os
import os.path

import torch
from torch.utils.data import DataLoader
from timeit import default_timer
from datetime import datetime
import time
import random
# import wandb
import numpy as np
from sklearn.linear_model import LinearRegression

from qcm_ml.orbnet_equi.config import AOConfig
from qcm_ml.orbnet_equi.util.data import MolFeature, MolDataset
from qcm_ml.orbnet_equi.util.utilities import Logger, get_unit_conversion, count_params
from qcm_ml.orbnet_equi.model import MolModel, ForceMolModel
from qcm_ml.orbnet_equi.util.trainer import get_loss_fn, get_optimizer, get_scheduler
from qcm_ml.orbnet_equi.models.model import ElementShift, LinearEffectiveCore, ChargeShift


def train_epoch(model, train_loader, optimizer, loss_fn, mae_fn, config, task_name=None):
    model.train()
    train_loss = 0
    train_mae = 0
    train_force_mae = 0 if config.forces else None
    for sample in train_loader:
        
        optimizer.zero_grad()
        sample = sample.to(config.device)

        pred = model(sample, task_name=task_name)
        y = sample.get_label(task_name=task_name)
        
        loss = loss_fn(y, pred)
        loss.backward()
        optimizer.step()

        if config.forces:
            # forces: y = label, force
            with torch.no_grad():
                mae = mae_fn(y[0], pred[0])
                force_mae = mae_fn(y[1], pred[1])
            train_force_mae += force_mae.detach().cpu().item()
            y[0].detach()
            y[1].detach()
            pred[0].detach()
            pred[1].detach()
        else:
            with torch.no_grad():
                mae = mae_fn(y, pred)
            y.detach()
            pred.detach()

        train_loss += loss.detach().cpu().item()
        train_mae += mae.detach().cpu().item()

    return train_loss, train_mae, train_force_mae


def test_epoch(model, test_loader, loss_fn, mae_fn, config, task_name=None):
    model.eval()
    test_loss = 0
    test_mae = 0
    test_force_mae = 0 if config.forces else None
    for sample in test_loader:
        with torch.no_grad():
            sample = sample.to(config.device)

            pred = model(sample, task_name=task_name)
            y = sample.get_label(task_name=task_name)
            loss = loss_fn(y, pred)

            if config.forces:
                mae = mae_fn(y[0], pred[0])
                force_mae = mae_fn(y[1], pred[1])
                test_force_mae += force_mae.detach().cpu().item()
                y[0].detach()
                y[1].detach()
                pred[0].detach()
                pred[1].detach()
            else:
                mae = mae_fn(y, pred)
                y.detach()
                pred.detach()

            test_loss += loss.detach().cpu().item()
            test_mae += mae.detach().cpu().item()

    return test_loss, test_mae, test_force_mae


def fit_linear_core(model, train_dataset, config):
    p_els = config.possible_elements
    train_x, train_y = LinearEffectiveCore.prep_linear_xy(
        train_dataset, p_els, charge_shift=config.charge_shift
    )
    model_eff_core = LinearEffectiveCore()
    model_eff_core.fit(train_x, train_y)
    coef = model_eff_core.get_coef(in_tensor=True)
    el_shifts = coef[:-1] if config.charge_shift else coef
    charge_shift = coef[-1] if config.charge_shift else None
    shifts = ElementShift(p_els, el_shifts).to(config.device)
    charge_shifts = ChargeShift(charge_shift.double()).to(config.device) if charge_shift else None
    model.orbnet_equi.shifts = shifts
    model.orbnet_equi.charge_shifts = charge_shifts


def fit_linear_intensive(model, train_dataset, config):
    ele_label_data = []
    NELEMENTS = max(config.possible_elements)
    for feature in train_dataset:
        molecule = feature.molecule
        num_els = np.zeros(NELEMENTS)
        for at_num in molecule.atomic_numbers:
            num_els[at_num - 1] += 1
        label = feature.get_label().item()
        ele_label_data.append([label * len(molecule.atomic_numbers)] + list(num_els))
    ele_label_data = np.array(ele_label_data)
    coeff = ele_label_data[:, 0].sum() / ele_label_data[:, 1:].sum()
    model.orbnet_equi.shifts.load(
        torch.arange(1, NELEMENTS + 1),
        torch.full((NELEMENTS,), coeff, dtype=torch.float64),
    ) 


def setup_config():
    parser = argparse.ArgumentParser()
    parser.add_argument("-R", "--run-name", type=str)
    parser.add_argument("--seed", help="Random seed for cuda", type=int)
    
    parser.add_argument("-D", "--datafile", action="append")
    parser.add_argument("--checkpoint", help="path to a checkpoint for initialization")
    parser.add_argument("--save", help="path to save the trained model")
    parser.add_argument("--config-file", type=str)
    
    parser.add_argument("-M", "--max-mol", type=int)
    parser.add_argument("-MT", "--max-test-mol", type=int)
    # parser.add_argument("-C", "--checkpoint-interval", type=int)
    parser.add_argument("-L", "--label", type=str)
    parser.add_argument("-ul", "--label-unit", type=str)
    parser.add_argument("-uo", "--output-unit", type=str)
    
    parser.add_argument("--forces", action="store_true")
    parser.add_argument("--force-label", type=str)
    parser.add_argument("--label-force-unit", type=str)
    parser.add_argument("--output-force-unit", type=str)
    
    parser.add_argument("-odim", "--output-dim", type=int)
    parser.add_argument("--decoding-mode", type=str)
    parser.add_argument("--reduce-op", type=str)
    parser.add_argument("--orbital-features", action="store_true")

    parser.add_argument(
        "--optimizer",
        type=str,
        choices=["torch_adam"],
        help="Name of the optimizer",
    )
    parser.add_argument("-me", "--max-epoch", type=int)
    parser.add_argument("-we", "--warmup-epoch", type=int)
    parser.add_argument("--max-lr", type=float, help="max learning rate")
    parser.add_argument(
        "--lr-scheduler",
        type=str,
        choices=["cyclical", "linear_warmup_cosine_annealing", "step_decay"],
        help="type of the lr scheduler",
    )
    parser.add_argument(
        "--loss-type", type=str, choices=["smoothL1", "mae", "l1"], default="smoothL1"
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="Number of CPU threads for dataloading",
    )
    parser.add_argument(
        "--norm-layer",
        type=str,
        choices=["node", "batch", "none"],
        help="Type of normalization layer",
    )
    parser.add_argument("--batch-size", type=int, help="batch size for each GPU")
    parser.add_argument("--linear-shift", action="store_true")
    parser.add_argument("--distributed", type=bool, default=False)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--local-rank", type=int)
    parser.add_argument("--world-size", type=int)
    args = parser.parse_args()

    if args.config_file:
        config = AOConfig.parse_file(args.config_file)
        config.config_file = args.config_file
    else:
        config = AOConfig()

    # Overriding order: command line > json > default
    if args.max_epoch:
        config.max_epoch = args.max_epoch
    if args.warmup_epoch:
        config.warmup_epoch = args.warmup_epoch
    if args.run_name:
        config.run_name = args.run_name
    if args.max_mol:
        config.max_mol = args.max_mol
    if args.max_test_mol:
        config.max_test_mol = args.max_test_mol
    if args.optimizer:
        config.optimizer = args.optimizer
    if args.max_lr:
        config.max_lr = args.max_lr
    if args.lr_scheduler:
        config.lr_scheduler = args.lr_scheduler
    if args.batch_size:
        config.batch_size = args.batch_size
    if args.datafile:
        config.datafile = args.datafile
    if args.save:
        config.save = args.save
    if args.checkpoint:
        config.checkpoint = args.checkpoint
    if args.checkpoint:
        config.checkpoint = args.checkpoint
    if args.datafile:
        config.datafile = args.datafile

    if args.norm_layer:
        config.enc_norm, config.graph_norm, config.dec_norm = (
            args.norm_layer,
            args.norm_layer,
            args.norm_layer,
        )
    if args.label:
        config.label = args.label
    if args.forces:
        config.forces = args.forces
        config.force_label = args.force_label
    if args.loss_type:
        config.loss_type = args.loss_type
    if args.decoding_mode:
        config.decoding_mode = args.decoding_mode
    if args.reduce_op:
        config.reduce_op = args.reduce_op
    if args.output_dim:
        config.output_dim = args.output_dim
    if args.output_unit:
        config.output_unit = args.output_unit
    if args.output_force_unit:
        config.output_force_unit = args.output_force_unit
    if args.linear_shift:
        assert config.decoding_mode in [
            "scalar",
            "spatial",
            "polarization",
            "scalarattentive",
        ]
        config.linear_shift = args.linear_shift
    config.orbital_features = args.orbital_features
    if args.debug:
        config.debug = args.debug

    return config, args


# General training script example.


def main():
    # 1. Parse arguments & load config

    config, args = setup_config()

    if not config.debug:
        time.sleep(random.random())
        if config.save is None:
            run_id = datetime.now().strftime("%Y_%m_%d_%H_%M_%S.%f") + "_" + config.run_name
            save_path = "./train_results/" + run_id
            config.save = save_path
        os.makedirs(config.save, exist_ok=True)
        if config.config_file is not None:
            # copy config file
            os.system(f"cp {config.config_file} {config.save}/config.json")
        logger = Logger(__name__, log_path=f"{config.save}/{config.run_name}.log")
    else:
        logger = Logger(__name__, debug=True)

    if torch.cuda.is_available():
        config.device = torch.device("cuda")
        torch.cuda.empty_cache()
    else:
        config.device = torch.device("cpu")
    logger.log("Device: ", config.device)

    # 2. Create model & Metric

    if config.forces:
        model = ForceMolModel(config)
    else:
        model = MolModel(config)
    logger.log("Model Parameters: ", count_params(model))

    # Load checkpoint if provided
    start_epoch = 0
    if config.checkpoint is not None:
        checkpoint = torch.load(config.checkpoint)
        model.load_state_dict(checkpoint["model_state_dict"], strict=False)
        start_epoch = checkpoint["epoch"] + 1

    # 3. Load data

    train_dataset = MolDataset(config, mode="train")
    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=config.batch_size,
        collate_fn=train_dataset.batcher,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=False,
    )
    val_dataset = MolDataset(config, mode="val")
    val_loader = DataLoader(
        dataset=val_dataset,
        batch_size=config.batch_size,
        collate_fn=val_dataset.batcher,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=False,
    )
    test_dataset = MolDataset(config, mode="test")
    test_loader = DataLoader(
        dataset=test_dataset,
        batch_size=config.batch_size,
        collate_fn=test_dataset.batcher,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=False,
    )

    train_size = len(train_dataset)
    val_size = len(val_dataset)
    test_size = len(test_dataset)

    logger.log("train size: ", train_size)
    logger.log("val size: ", val_size)
    logger.log("test size: ", test_size)

    # 4. Train model

    logger.log("Training Started At: ", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

    if config.linear_shift:
        if config.decoding_mode == "scalar":
            fit_linear_core(model, train_dataset, config)
        elif config.decoding_mode == "scalarattentive":
            fit_linear_intensive(model, train_dataset, config)

    # run = wandb.init(project="qcm_ml")

    optimizer = get_optimizer(model, config)
    scheduler = get_scheduler(optimizer, config)
    if config.checkpoint is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    loss_fn = get_loss_fn(config.loss_type, forces=config.forces)
    mae_fn = torch.nn.L1Loss(reduction="sum")

    model.to(config.device)

    mae_disp_units = ["mhartree", "meV", "kcal/mol"]
    # f_mae_disp_units = ["hartree/bohr", "eV/A", "kcal/mol/A"]
    f_mae_disp_units = None
    min_val_mae = float("inf")
    for ep in range(start_epoch, config.max_epoch):
        t1 = default_timer()

        train_loss, train_mae, train_f_mae = train_epoch(
            model, train_loader, optimizer, loss_fn, mae_fn, config
        )
        val_loss, val_mae, val_f_mae = test_epoch(
            model, val_loader, loss_fn, mae_fn, config
        )

        scheduler.step()

        t2 = default_timer()

        logger.log("\nEpoch ", ep, ", Step Time: {:.3f}".format(t2 - t1))
        logger.log_result(
            "train",
            train_loss / train_size,
            train_mae / train_size,
            config.loss_type,
            config.output_unit,
            mae_disp_units,
            f_mae=train_f_mae / train_size if config.forces else None,
            f_in_unit=config.output_force_unit,
            f_out_units=f_mae_disp_units,
        )
        logger.log_result(
            "val",
            val_loss / val_size,
            val_mae / val_size,
            config.loss_type,
            config.output_unit,
            mae_disp_units,
            f_mae=val_f_mae / val_size if config.forces else None,
            f_in_unit=config.output_force_unit,
            f_out_units=f_mae_disp_units,
        )

        if not config.debug:
            if val_mae < min_val_mae:
                checkpoint = {
                    "epoch": ep,
                    "model_state_dict": model.cpu().state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                }
                torch.save(checkpoint, os.path.join(config.save, "checkpoint.pt"))
                model.to(config.device)
                min_val_mae = val_mae
    
    test_loss, test_mae, test_f_mae = test_epoch(
        model, test_loader, loss_fn, mae_fn, config
    )
    logger.log("\nTest Result:")
    logger.log_result(
        "test",
        test_loss / test_size,
        test_mae / test_size,
        config.loss_type,
        config.output_unit,
        mae_disp_units,
        f_mae=test_f_mae / test_size if config.forces else None,
        f_in_unit=config.output_force_unit,
        f_out_units=f_mae_disp_units,
    )


if __name__ == "__main__":
    main()
