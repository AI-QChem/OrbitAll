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
import pandas as pd

PROJECT_NAME = "PROJECT"
ENTITY_NAME = "ENTITY"

def evaluate(trainer, loader=None, metric=None, mode="val", save_at=None):
    if loader is None:
        raise ValueError(f"Loader is not given. Please give a loader.")
    if metric is None:
        raise ValueError(f"Metric is not given. Please give a metric.")
    if save_at is None:
        raise ValueError(f"save_at is not given. Please give a save_at.")
    
    metric.reset_on_epoch(epoch=0)
    
    trainer.model.eval()
    energy_mae_fn = torch.nn.L1Loss(reduction="mean")
    force_mae_fn = torch.nn.L1Loss(reduction="mean")
    
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(trainer.device)
            pred = trainer.model(batch)
            metric.calc(batch, pred, trainer.model)
            metric.update()
            
            energy_pred = pred[0].squeeze() + batch.base_label.squeeze()
            energy_true = batch.label.squeeze()
            energy_ae = torch.abs(energy_pred - energy_true)
            natoms = batch.lr_vl.batch_num_nodes.squeeze()
            energy_per_atom_ae = energy_ae / natoms
            spin = batch.spin.squeeze()
            charge = batch.lr_vl.ndata["charge"].squeeze()
            force_mae = torch.abs(pred[1] - batch.forces).mean(dim=1)
            nmol = len(natoms)
            mol_ids = torch.repeat_interleave(
                torch.arange(nmol, device=force_mae.device),
                natoms
            )
            force_mae_sum = torch.zeros(nmol, device=force_mae.device)
            force_mae_sum.scatter_add_(0, mol_ids, force_mae)
            force_mae = force_mae_sum / natoms
            elem_ids = batch.lr_vl.ndata["atomic_numbers"] - 1
            elem_counts = torch.zeros(nmol, 83, device=natoms.device, dtype=torch.long)
            elem_counts.index_put_(
                (mol_ids, elem_ids),
                torch.ones_like(elem_ids, dtype=elem_counts.dtype),
                accumulate=True
            )
            
            results = {
                "name": batch.name,
                "energy_pred": energy_pred.tolist(),
                "energy_true": energy_true.tolist(),
                "energy_ae": energy_ae.tolist(),
                "energy_per_atom_ae": energy_per_atom_ae.tolist(),
                "force_mae": force_mae.tolist(),
                "natoms": natoms.tolist(),
                "spin": spin.tolist(),
                "charge": charge.tolist(),
                **{str(i): elem_counts[:, i-1].tolist() for i in range(1, 84)},
            }
            
            df = pd.DataFrame(results)
            df.to_csv(save_at, index=False, mode='a', header=not os.path.exists(save_at))
    
    if trainer.distributed:
        metric.run_global_sum(device=trainer.device)

    metrics = metric.get_metrics()
    trainer.logger.log_result(
        loader.dataset.name,
        metrics["loss"],
        mae=metrics["mae"],
        per_atom_mae=metrics.get("per_atom_mae", None),
        f_mae=metrics.get("force_mae", None),
    )

def main():
    
    """ Parse Arguments & Load Config """
    # 1. Parse arguments & load config

    args = setup_args()
        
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

    test_stream = OrbitAllShardStream(
        args,
        mode="test",
        name="test",
        drop_last=False
    )
    
    test_loader = DataLoader(
        test_stream,
        batch_size=None,
        num_workers=8,
        pin_memory=True,
    )
    trainer.register_loader(test_loader, mode="test")
    
    """ Test """
    # 4. Test
    
    trainer.to(device)
    if args.distributed:
        trainer.distribute(args.local_rank)
    print(f"[rank {dist.get_rank()}] params after distribute: {sum(p.numel() for p in trainer.model.parameters())}")
    print(f"[rank {dist.get_rank()}] model device: {next(trainer.model.parameters()).device}")
    
    evaluate(
        trainer, loader=test_loader, metric=trainer.test_metrics[0],
        mode="test", save_at=os.path.join(args.save_dir, f"test_results_{args.rank}.csv")
    )

        
if __name__ == "__main__":
    main()