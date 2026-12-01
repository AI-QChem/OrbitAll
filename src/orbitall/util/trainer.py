import torch
import torch.distributed as dist
import numpy as np
from typing import Dict, Any, List

from torch.utils.data import DataLoader
from torch.optim.swa_utils import AveragedModel, SWALR
from sklearn.linear_model import LinearRegression

from .constants import POSSIBLE_ELEMENTS
from .utilities import (
    save_on_master,
    TrainLogger,
    get_unit_conversion,
    is_main_process,
    global_sum_tensor
)
from .optim import get_optimizer, get_scheduler
import os
from timeit import default_timer

from ema_pytorch import EMA
from .metric import Metric, DefaultMetric, PerAtomMetric, EnergyForceMetric, PerAtomEnergyForceMetric

def get_metric_class(type) -> type[Metric]:
    type = type.lower()
    if type in ["default", "energy"]:
        return DefaultMetric
    elif type in ["per_atom", "energy_per_atom"]:
        return PerAtomMetric
    elif type == "energy_force":
        return EnergyForceMetric
    elif type == "per_atom_energy_force":
        return PerAtomEnergyForceMetric
    else:
        raise NotImplementedError(f"Unsupported metric type: {type}")
    
class MolTrainer:
    """
    Trains a model with given config.
    """
    
    def __init__(
        self,
        model,
        args,
        logger=None,
        device=torch.device("cpu")
    ):
        self.config = args
        self.min_val_loss = float("inf")
        self.model = model
        if logger is None:
            self.logger = TrainLogger(
                self.config.run_name,
                debug=True, # automatically goes debugging mode
                loss_type=self.config.optim["loss_type"],
                log_path=os.path.join(self.config.save_dir, "train.log"),
                in_unit=self.config.data["output_unit"],
                out_units=self.config.mae_disp_units,
                quiet=(not is_main_process())
            )
        else:
            self.logger = logger
        
        self.count_for_scheduler_step = 0
        self.count_for_val_step = 0
        self.count_for_epoch_step = 0

        self.distributed = False
        self.forces = self.config.forces # learning forces or not
        self.delta_learning = self.config.delta_learning # learning delta or not
        self.reduction = self.config.optim.get("loss_reduction", "mean")
        self.mae_type = self.config.optim.get("mae_type", "scalar")
        self.max_atom_batching = self.config.data.get("max_atom_batching", False)

        self.swa = self.config.swa
        self.optimizer = get_optimizer(self.model, self.config.optim["optimizer"])
        if self.swa:
            assert self.config.optim["lr_scheduler"]["name"] in ["swalr", "swa_lr"], "SWA requires swalr or swa_lr scheduler."
            self.swa_model = AveragedModel(self.model)
            self.scheduler = SWALR(
                self.optimizer,
                swa_lr=self.config.optim["lr_scheduler"].get("swa_lr", 0.00001),
                anneal_epochs=self.config.optim["lr_scheduler"].get("anneal_epochs", 5),
                anneal_strategy=self.config.optim["lr_scheduler"].get("anneal_strategy", "cos"),
            )
        else:
            self.scheduler = get_scheduler(self.optimizer, self.config.optim["lr_scheduler"])
        
        self.epoch = 0 # number of epochs
        self.val_loss = 0
        self.n_steps = 0 # number of batches
        self.training_time = 0
        
        # Checkpointing / Load pretrained
        if args.load_checkpoint:
            assert args.checkpoint_dir is not None, "checkpoint_dir is not set."
            self.load_checkpoint(args.checkpoint_dir)
            
        if args.load_pretrained:
            assert args.pretrained_dir is not None, "pretrained_dir is not set."
            checkpoint = torch.load(args.pretrained_dir)
            self.model.load_state_dict(checkpoint["model_state_dict"], strict=False)
        
        self.ema_model = None
        if "ema" in self.config.optim:
            self.ema_model = EMA(self.model, beta=self.config.optim["ema"]["decay"])
        self.max_gradient_norm = self.config.optim.get("max_gradient_norm", None)
        
        # Stopping / Validation / Scheduler
        self.stop_training = False
        self.stop_epoch = False
        if not self.config.optim["step_scheduler_every"].split(" ")[1] in ["batch", "epoch", "val"]:
            raise ValueError(f"Invalid step_scheduler_every: {self.config.optim['step_scheduler_every']}")

        n_sched_steps, sched_unit = self.config.optim["step_scheduler_every"].split(" ")
        self.step_scheduler_every = (int(n_sched_steps), sched_unit)

        if not self.config.optim["notify_scheduler"] in ["none", "epoch", "val_loss"]:
            raise ValueError(f"Invalid notify_scheduler: {self.config.optim['notify_scheduler']}")
        
        self.notify_scheduler = self.config.optim["notify_scheduler"]

        if not self.config.optim["val_every"].split(" ")[1] in ["batch", "epoch"]:
            raise ValueError(f"Invalid val_every: {self.config.optim['val_every']}")
        
        n_val_steps, val_unit = self.config.optim["val_every"].split(" ")
        self.val_every = (int(n_val_steps), val_unit)
        if "epoch_every" in self.config.optim:
            n_epoch_steps, epoch_unit = self.config.optim["epoch_every"].split(" ")
            self.epoch_every = (int(n_epoch_steps), epoch_unit)
        else:
            self.epoch_every = None
        
        self.stopping_conditions = self.config.optim.get("stopping_conditions", None)
        self.ES_patience = self.config.optim.get("early_stopping_patience", None)
        self.ES_delta = self.config.optim.get("early_stopping_delta_MAE_meV", None) 
        if self.ES_patience is None or self.ES_delta is None:
            print("\n Using default early stopping parameters: patience=100, delta=0.5 meV\n")
            self.ES_patience = 100
            self.ES_delta = 0.5
        self.min_val_mae = float("inf")

        # Loaders
        self.MetricClass = get_metric_class(self.config.optim.get("metric_type", "default"))
        self.train_set = None
        self.val_loaders: List[DataLoader] = []
        self.test_loaders: List[DataLoader] = []
        self.train_metric = None
        self.val_metrics: List[Metric] = [] # Each loader has its own metric
        self.test_metrics: List[Metric] = [] # Each loader has its own metric

        self.device = device
        if not os.path.exists(self.config.save_dir):
            os.makedirs(self.config.save_dir)

        # Retrain if NaN loss
        self.retrain_due_to_nan_loss = False
            
    def to(self, device):
        self.model = self.model.to(device)
        self.device = device
        if self.ema_model is not None:
            self.ema_model.to(device)
        for state in self.optimizer.state.values():
            for k, v in state.items():
                if isinstance(v, torch.Tensor):
                    state[k] = v.to(self.device)
        
    
    def register_loader(self, loader: DataLoader, mode: str = "train"):
        """
        Register a data loader.

        Args:
            loader: DataLoader to register
            mode: 'train', 'val', or 'test'
        """
        if mode == "train":
            self.train_loader = loader
            self.train_metric = self.MetricClass(config=self.config, mode="train")
        elif mode == "val":
            self.val_loaders.append(loader)
            self.val_metrics.append(self.MetricClass(config=self.config, mode="val"))
        elif mode == "test":
            self.test_loaders.append(loader)
            self.test_metrics.append(self.MetricClass(config=self.config, mode="test"))
        else:
            raise ValueError(f"Invalid mode: {mode}")
    
    def fit(self, log=True):
        # start_epoch = self.epoch
        while True:
            self.train_epoch(log=log)
            if self.stop_training:
                break
            if self.retrain_due_to_nan_loss:
                break
    
    def train_epoch(self, loader=None, metric: Metric = None, log=True):
        if loader is None:
            loader = self.train_loader
        if metric is None:
            metric = self.train_metric
        self.stop_epoch = False
        t1 = default_timer()
        
        self.logger.update_epoch(self.epoch)
        metric.reset_on_epoch(epoch=self.epoch)
        for batch in loader:
            self.model.train()
            self.optimizer.zero_grad()
            batch = batch.to(self.device)
            pred = self.model(batch)
            
            metric.calc(batch, pred, self.model)
            metric.loss.backward()
            if self.max_gradient_norm is not None:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.max_gradient_norm
                )
            self.optimizer.step()
            metric.update()
            
            if self.ema_model is not None:
                self.ema_model.update()
            
            self.step("batch")
            if self.stop_training:
                return
            if self.stop_epoch:
                break
            
        if self.distributed:
            metric.run_global_sum(device=self.device)
        if log:
            metrics = metric.get_metrics()
            self.logger.log_result(
                "train",
                metrics["loss"],
                mae=metrics["mae"],
                per_atom_mae=metrics.get("per_atom_mae", None),
                f_mae=metrics.get("force_mae", None),
            )
        
        self.step("epoch")
        
        train_time = default_timer() - t1
        self.training_time += train_time
        self.save_checkpoint(os.path.join(self.config.save_dir, f"checkpoint.pth"))
        if log:
            self.logger.log("Step Time: {:.3f}\n".format(train_time))
    
    def evaluate(self, loader=None, metric: Metric = None, mode="val", log=True):
        if loader is None:
            raise ValueError(f"Loader is not given. Please give a loader.")
        if metric is None:
            raise ValueError(f"Metric is not given. Please give a metric.")
        
        metric.reset_on_epoch(epoch=self.epoch)
        
        self.model.eval()
        with torch.no_grad():
            for batch in loader:
                batch = batch.to(self.device)
                pred = self.model(batch)
                metric.calc(batch, pred, self.model)
                metric.update()
        
        if self.distributed:
            metric.run_global_sum(device=self.device)
        if log:
            metrics = metric.get_metrics()
            self.logger.log_result(
                loader.dataset.name,
                metrics["loss"],
                mae=metrics["mae"],
                per_atom_mae=metrics.get("per_atom_mae", None),
                f_mae=metrics.get("force_mae", None),
            )
    
    def evaluate_multiple_loaders(self, loaders, metrics, mode="val", log=True):
        if len(loaders) == 0:
            return
        eval_loss_total = 0
        eval_mae_total = 0
        eval_size = 0
        eval_per_atom_mae_total = None
        eval_force_mae_total = None
        for loader, metric in zip(loaders, metrics):
            self.evaluate(loader, metric, mode=mode, log=log)
            eval_loss_total += metric.loss_total
            eval_mae_total += metric.mae_total
            if hasattr(metric, "per_atom_mae_total"):
                if eval_per_atom_mae_total is None:
                    eval_per_atom_mae_total = 0
                eval_per_atom_mae_total += metric.per_atom_mae_total
            if hasattr(metric, "force_mae_total"):
                if eval_force_mae_total is None:
                    eval_force_mae_total = 0
                eval_force_mae_total += metric.force_mae_total
            eval_size += metric.count
        self.val_loss = eval_loss_total
        unit_conv = get_unit_conversion(self.config.data["output_unit"], "meV")
        self.val_mae = eval_mae_total / eval_size * unit_conv
        if eval_per_atom_mae_total is not None:
            self.val_per_atom_mae = eval_per_atom_mae_total / eval_size * unit_conv
        if eval_force_mae_total is not None:
            self.val_f_mae = eval_force_mae_total / eval_size * get_unit_conversion(self.config.data["output_forces_unit"], "meV/angstrom")

        if mode == "val":
            epochs_since_last_improve = self.epoch - getattr(self, "best_epoch", self.epoch)
            if self.val_mae < self.min_val_mae - self.ES_delta:
                self.min_val_mae = self.val_mae
                self.best_epoch = self.epoch
                epochs_since_last_improve = 0

            if epochs_since_last_improve >= self.ES_patience:
                print(f"\nEarly stopping triggered after {self.ES_patience} validations without improvement.\n")
                self.stop_training = True

            if eval_loss_total < self.min_val_loss: # always saving the best model
                self.min_val_loss = eval_loss_total
                self.save_checkpoint(os.path.join(self.config.save_dir, "best_model.pth"))
            
            self.step("val")
            
        if self.distributed:
            dist.barrier(device_ids=[self.device.index])
        if log and len(loaders) > 1:
            self.logger.log_result(
                f"{mode}_all",
                eval_loss_total / eval_size,
                mae=eval_mae_total / eval_size,
                per_atom_mae=eval_per_atom_mae_total / eval_size if eval_per_atom_mae_total is not None else None,
                f_mae=eval_force_mae_total / eval_size if eval_force_mae_total is not None else None,
            )
    
    def distribute(self, local_rank):
        self.rank = int(os.environ.get("RANK", "-1"))
        self.world = int(os.environ.get("WORLD_SIZE", "-1"))
        lr = int(os.environ.get("LOCAL_RANK", local_rank))
        self.model = torch.nn.parallel.DistributedDataParallel(
            self.model,
            device_ids=[lr],
            output_device=lr,
            static_graph=True,
        )
        self.distributed = True
        
    def step(self, step):
        """
        Updates all relevant counters.
        
        Triggers scheduler step when the count matches step_scheduler_every,
        and/or triggers validation when the count matches val_every,
        and/or triggers stopping when the count matches stopping_conditions.
        """
        if step == "batch":
            self.n_steps += 1
        elif step == "epoch":
            self.epoch += 1
        
        n_val_steps, val_unit = self.val_every
        n_sched_steps, sched_unit = self.step_scheduler_every
        if self.epoch_every is not None:
            n_epoch_steps, epoch_unit = self.epoch_every

        if step == val_unit:
            self.count_for_val_step += 1
        if step == sched_unit:
            self.count_for_scheduler_step += 1
        if self.epoch_every is not None and step == epoch_unit:
            self.count_for_epoch_step += 1
            if self.count_for_epoch_step == n_epoch_steps:
                self.count_for_epoch_step = 0
                self.stop_epoch = True
        
        # Trigger validation when the count matches val_every
        if self.count_for_val_step == n_val_steps:
            self.count_for_val_step = 0
            self.evaluate_multiple_loaders(self.val_loaders, self.val_metrics, mode="val", log=True)
            
        # Trigger scheduler step when the count matches step_scheduler_every
        if self.count_for_scheduler_step == n_sched_steps:
            self.count_for_scheduler_step = 0
            if self.notify_scheduler == "none":
                self.scheduler.step()
            elif self.notify_scheduler == "epoch":
                self.scheduler.step(self.epoch)
            elif self.notify_scheduler == "val_loss":
                self.scheduler.step(self.val_loss)
            if self.swa:
                self.swa_model.update_parameters(self.model)

        # Trigger stopping when the count matches stopping_conditions
        if self.stopping_conditions is not None:
            for condition in self.stopping_conditions:
                metric = 0
                if condition["metric"] == "epoch":
                    metric = self.epoch
                elif condition["metric"] == "n_steps":
                    metric = self.n_steps
                elif condition["metric"] == "training_time":
                    metric = self.training_time
                elif condition["metric"] == "lr":
                    metric = self.lr
                
                value = condition["value"]
                if (condition["condition"] == "less") and (metric < value):
                    self.stop_training = True
                    break
                elif (condition["condition"] == "greater") and (metric > value):
                    self.stop_training = True
                    break
                elif (condition["condition"] == "equal") and (metric == value):
                    self.stop_training = True
                    break
                elif (condition["condition"] == "geq") and (metric >= value):
                    self.stop_training = True
                    break
                elif (condition["condition"] == "leq") and (metric <= value):
                    self.stop_training = True
                    break
    
    def fit_shifts(self, dataset):
        shifts_path = os.path.join(self.config.save_dir, "shifts.pth")
        if os.path.exists(shifts_path) and not self.config.new_shifts:
            return
        if hasattr(self.config, "possible_elements"):
            possible_elements = self.config.possible_elements
        else:
            possible_elements = POSSIBLE_ELEMENTS
        solvent_shift = hasattr(self.config, "solvents") and self.config.solvents is not None and len(self.config.solvents) > 1
        charge_shift = self.config.charge_shift
        X, y = self._prep_linear(dataset, possible_elements, charge_shift=charge_shift, solvent_shift=solvent_shift)
        
        X_n_els = X["n_els"]
        if self.config.charge_shift:
            X_charges = X["charges"]
        if solvent_shift:
            X_solvents = X["solvents"]
        
        shifts = {"unit": self.config.data["output_unit"]}
        
        if self.config.elementwise_shift and not solvent_shift:
            elementwise_linear = LinearRegression(fit_intercept=False)
            elementwise_linear.fit(X_n_els, y)
            shifts["elementwise_shift"] = {
                "shifts": torch.tensor(elementwise_linear.coef_, dtype=torch.float32),
                "elements": possible_elements,
                "reduction": "sum" # TODO: add other reductions
            }
            y -= elementwise_linear.predict(X_n_els)
        elif self.config.elementwise_shift and solvent_shift:
            shifts[f"solventwise_elementwise_shift"] = { "solvents": self.config.solvents }
            for i, solvent in enumerate(self.config.solvents):
                X_n_els_solvent = X_n_els[X_solvents == i]
                y_solvent = y[X_solvents == i]
                elementwise_linear = LinearRegression(fit_intercept=False)
                elementwise_linear.fit(X_n_els_solvent, y_solvent)
                shifts[f"solventwise_elementwise_shift"][i] = {
                    "shifts": torch.tensor(elementwise_linear.coef_, dtype=torch.float32),
                    "elements": possible_elements,
                    "reduction": "sum" # TODO: add other reductions
                }
                print(solvent, elementwise_linear.coef_[:9])
                y[X_solvents == i] -= elementwise_linear.predict(X_n_els_solvent)
        
        y = torch.from_numpy(y)
        if charge_shift:
            X_charges = torch.from_numpy(X_charges).int().squeeze()
            max_q = torch.max(X_charges.abs()).item()
            charge_shifts = torch.zeros(2 * max_q + 1)
            for q in range(-max_q, max_q + 1):
                mask = X_charges == q
                if mask.any():
                    charge_shifts[q + max_q] = torch.mean(y[mask])
            shifts["charge_shift"] = {
                "shifts": charge_shifts,
                "max_charge": max_q
            }
            y = y - charge_shifts[X_charges + max_q]
        
        if self.config.normalize_label:
            mean = torch.mean(y)
            std = torch.std(y)
            shifts["normalizer"] = {
                "post_shift_mean": mean,
                "post_shift_std": std
            }
            # TODO: add support for normalizing forces
            if self.config.forces:
                raise NotImplementedError("Normalizing forces is not implemented yet.")
                shifts["normalizer"]["force_mean"] = 0.0
                shifts["normalizer"]["force_std"] = 1.0
        torch.save(shifts, shifts_path)
    
    def _prep_linear(self, dataset, p_els, charge_shift=False, solvent_shift=False):
        """p_els = possible elements"""
        
        n_mols = len(dataset)
        mol_n_els = []
        mol_solvents = []
        labels = []
        charges = []
        
        for i in range(n_mols):
            mol_feat = dataset[i]
            label = mol_feat.get_label(delta_learning=self.delta_learning).item()
            labels.append(label)
            n_els = []
            for el in p_els:
                n_el = np.sum(mol_feat.atomic_numbers.numpy() == el)
                n_els.append(n_el)
            if charge_shift:
                charges.append(mol_feat.charge.numpy())
            mol_n_els.append(n_els)
            if solvent_shift:
                mol_solvents.append(mol_feat.solvent[0].item())
        
        X = {}
        X["n_els"] = np.array(mol_n_els)
        if charge_shift:
            X["charges"] = np.array(charges)
        if solvent_shift:
            X["solvents"] = np.array(mol_solvents)
        return (X, np.array(labels))
    
    def load_shifts(self, path=None):
        if path is None:
            path = os.path.join(self.config.save_dir, "shifts.pth")
        shifts = torch.load(path)
        scale = get_unit_conversion(shifts["unit"], self.config.data["output_unit"])
        if "normalizer" in shifts:
            if "normalize_label" in self.config and self.config.normalize_label:
                if "forces" in self.config and self.config.forces:
                    force_scale = get_unit_conversion(shifts["force_unit"], self.config.data["output_force_unit"])
                    self.model.load_energy_force_normalizer(
                        shifts["normalizer"]["post_shift_mean"] * scale,
                        shifts["normalizer"]["post_shift_std"] * scale,
                        shifts["normalizer"]["force_mean"] * force_scale,
                        shifts["normalizer"]["force_std"] * force_scale
                    )
                else:
                    self.model.load_normalizer(
                        shifts["normalizer"]["post_shift_mean"] * scale,
                        shifts["normalizer"]["post_shift_std"] * scale
                    )
        if "elementwise_shift" in shifts and self.config.elementwise_shift:
            self.model.load_elementwise_shift(
                shifts["elementwise_shift"]["elements"],
                shifts["elementwise_shift"]["shifts"] * scale,
                reduction=shifts["elementwise_shift"]["reduction"]
            )
        elif "solventwise_elementwise_shift" in shifts and self.config.elementwise_shift:
            for new_idx, solvent in enumerate(self.config.solvents):
                idx = shifts["solventwise_elementwise_shift"]["solvents"].index(solvent)
                self.model.load_solventwise_elementwise_shift(
                    shifts["solventwise_elementwise_shift"][idx]["elements"],
                    new_idx,
                    shifts["solventwise_elementwise_shift"][idx]["shifts"] * scale,
                    reduction=shifts["solventwise_elementwise_shift"][idx]["reduction"]
                )
        if "charge_shift" in shifts and self.config.charge_shift:
            self.model.load_charge_shift(
                shifts["charge_shift"]["max_charge"],
                shifts["charge_shift"]["shifts"] * scale
            )
        elif "linear_charge_shift" in shifts and self.config.charge_shift:
            self.model.load_linear_charge_shift(
                shifts["linear_charge_shift"]["shifts"] * scale
            )
    
    def save_checkpoint(self, filepath: str):
        """
        Save training checkpoint.

        Args:
            filepath: Path to save checkpoint
        """
        model = self.model.module if isinstance(self.model, torch.nn.parallel.DistributedDataParallel) else self.model
        checkpoint = {
            "epoch": self.epoch,
            "model_state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "trainer_state_dict": self.state_dict(),
        }
        save_on_master(checkpoint, filepath)
        # self.model = self.model.to(self.device)
        
    def load_checkpoint(self, filepath: str):
        """
        Load training checkpoint.

        Args:
            filepath: Path to checkpoint
        """
        if not os.path.exists(filepath):
            return

        checkpoint = torch.load(filepath, weights_only=False)
        self.model.load_state_dict(checkpoint["model_state_dict"], strict=False)
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.load_state_dict(checkpoint["trainer_state_dict"])

    def state_dict(self) -> Dict[str, Any]:
        """Get trainer state dict."""
        return {
            "epoch": self.epoch,
            "n_steps": self.n_steps,
            "training_time": self.training_time,
            "val_loss": self.val_loss,
            "min_val_loss": self.min_val_loss,
            "count_for_scheduler_step": self.count_for_scheduler_step,
            "count_for_val_step": self.count_for_val_step,
            "delta_learning": self.delta_learning,
        }
    
    def load_state_dict(self, state_dict: Dict[str, Any]):
        """Load trainer state dict."""
        self.epoch = state_dict.get("epoch", 0)
        self.n_steps = state_dict.get("n_steps", 0)
        self.training_time = state_dict.get("training_time", 0.0)
        self.val_loss = state_dict.get("val_loss", 0.0)
        self.min_val_loss = state_dict.get("min_val_loss", float("inf"))
        self.count_for_scheduler_step = state_dict.get("count_for_scheduler_step", 0)
        self.count_for_val_step = state_dict.get("count_for_val_step", 0)
        self.delta_learning = state_dict.get("delta_learning", False)
        if "n_params" in state_dict:
            self.n_params = state_dict["n_params"]
    
    @property
    def lr(self):
        return self.optimizer.param_groups[0]["lr"]

    @property
    def n_params(self):
        return sum(p.numel() for p in self.model.parameters())

    def get_memory_stats(self) -> Dict[str, float]:
        """Get GPU memory statistics in MB."""
        if not torch.cuda.is_available():
            return {}

        return {
            "allocated_mb": torch.cuda.memory_allocated() / 1024**2,
            "reserved_mb": torch.cuda.memory_reserved() / 1024**2,
            "peak_allocated_mb": torch.cuda.max_memory_allocated() / 1024**2,
            "peak_reserved_mb": torch.cuda.max_memory_reserved() / 1024**2,
        }