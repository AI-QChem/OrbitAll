import torch
import torch.nn as nn

from typing import Dict

from orbitall.util.optim import get_loss_fn
from orbitall.util.utilities import global_sum_tensor

# TODO: add distributed support

class AverageMeter:
    def __init__(self, mode="mean"):
        self.reset()
        self.mode = mode
        if mode not in ["mean", "sum"]:
            raise ValueError(f"Invalid mode: {mode}")
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
        
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

class Metric:
    """
    Metric for trainings.
    Use like:
    ```
    ...
    metric.calc(feat, pred, model)
    metric.loss.backward()
    self.optimizer.step() # !! Important: call optimizer.step() before metric.update().
    metric.update() # !! This detaches the loss and mae from the graph.
    ...
    print(metric.get_metrics()["loss"])
    print(metric.get_metrics()["mae"])
    ```
    """

    def __init__(self, **kwargs):
        self.epoch = 0
        self.loss = None
        self.mae = None
        self.batch_size = 0
        self.reset()
        
    def get_metrics(self) -> Dict[str, float]:
        raise NotImplementedError("Subclasses must implement this method")
    
    def calc(self, feat, pred, model=None):
        raise NotImplementedError("Subclasses must implement this method")
    
    def update(self):
        raise NotImplementedError("Subclasses must implement this method")
    
    def run_global_sum(self):
        raise NotImplementedError("Subclasses must implement this method")
    
    def reset_on_epoch(self, epoch=None):
        if epoch is not None:
            self.epoch = epoch
        else:
            self.epoch += 1
        self.reset()
    
    def reset(self):
        self.loss_total = 0.0
        self.mae_total = 0.0
        self.count = 0

    def to(self, device):
        self.device = device
        self.mae_fn = self.mae_fn.to(device)
        self.loss_fn = self.loss_fn.to(device)
        

# default metric for training on general prediction tasks.
class DefaultMetric(Metric):
    def __init__(self, config=None, mode="train", **kwargs):
        super().__init__(**kwargs)
        if mode not in ["train", "eval", "val", "test"]:
            raise ValueError(f"Invalid mode: {mode}")
        if mode in ["val", "test"]:
            self.mode = "eval"
        else:
            self.mode = mode
        self.delta_learning = config.delta_learning
        self.normalize_label = config.normalize_label
        self.loss_reduction = config.optim.get("loss_reduction", "mean")
        self.loss_fn = get_loss_fn(
            config.optim.get("loss_type", "smoothl1"),
            reduction=self.loss_reduction,
        )
        self.mae_fn = nn.L1Loss(reduction="mean")

    def calc(self, feat, pred, model=None):
        y = feat.get_label(delta_learning=self.delta_learning)
        self.batch_size = len(feat.name)
        self.calc_loss(y, pred, model)
        self.calc_mae(y, pred, model)
    
    def calc_loss(self, y, pred, model=None):
        if self.normalize_label:
            y = model.normalizer.transform(y)
        if self.mode == "train":
            self.loss = self.loss_fn(y, pred)
        else:
            with torch.no_grad():
                self.loss = self.loss_fn(y, pred)
    
    def calc_mae(self, y, pred, model=None):
        with torch.no_grad():
            if self.normalize_label:
                y = model.normalizer.inverse_transform(y)
                pred = model.normalizer.inverse_transform(pred)
            self.mae = self.mae_fn(y, pred)
    
    def update(self):
        self.loss = self.loss.detach().cpu().item()
        self.mae = self.mae.detach().cpu().item()
        if self.loss_reduction == "mean":
            self.loss = self.loss * self.batch_size
        self.loss_total += self.loss
        self.mae_total += self.mae * self.batch_size
        self.count += self.batch_size
        
    def get_metrics(self):
        return {
            "loss": self.loss_total / self.count,
            "mae": self.mae_total / self.count,
        }

class PerAtomMetric(DefaultMetric):
    def __init__(self, config=None, mode="train", **kwargs):
        super().__init__(config, mode=mode)
        self.per_atom_mae = None
        self.natoms = None
    
    def reset(self):
        self.loss_total = 0.0
        self.mae_total = 0.0
        self.per_atom_mae_total = 0.0
        self.count = 0

    def calc(self, feat, pred, model=None):
        y = feat.get_label(delta_learning=self.delta_learning)
        self.batch_size = len(feat.name)
        self.natoms = feat.natoms.unsqueeze(1)
        self.calc_loss(y, pred, model)
        self.calc_mae(y, pred, model)
    
    def calc_mae(self, y, pred, model=None):
        with torch.no_grad():
            if self.normalize_label:
                y = model.normalizer.inverse_transform(y)
                pred = model.normalizer.inverse_transform(pred)
            self.mae = self.mae_fn(y, pred)
            self.per_atom_mae = self.mae_fn(y / self.natoms, pred / self.natoms)
    
    def update(self):
        self.loss = self.loss.detach().cpu().item()
        self.mae = self.mae.detach().cpu().item()
        self.per_atom_mae = self.per_atom_mae.detach().cpu().item()
        if self.loss_reduction == "mean":
            self.loss = self.loss * self.batch_size
        self.loss_total += self.loss
        self.mae_total += self.mae * self.batch_size
        self.per_atom_mae_total += self.per_atom_mae * self.batch_size
        self.count += self.batch_size
    
    def get_metrics(self):
        return {
            "loss": self.loss_total / self.count,
            "mae": self.mae_total / self.count,
            "per_atom_mae": self.per_atom_mae_total / self.count
        }
        
        
class EnergyForceMetric(Metric): # assumes per-atom metrics needed
    def __init__(self, config=None, mode="train", **kwargs):
        super().__init__(**kwargs)
        if mode not in ["train", "eval", "val", "test"]:
            raise ValueError(f"Invalid mode: {mode}")
        if mode in ["val", "test"]:
            self.mode = "eval"
        else:
            self.mode = mode
        self.delta_learning = config.delta_learning
        self.normalize_label = config.normalize_label
        self.energy_coeff = config.optim.get("energy_coeff", 1.0)
        self.force_coeff = config.optim.get("force_coeff", 1.0)
        self.loss_reduction = config.optim.get("loss_reduction", "mean")
        
        self.per_atom_mae = None
        self.natoms = None
        self.force_mae = None
        
        self.energy_loss_fn = get_loss_fn(
            config.optim.get("loss_type", "smoothl1"),
            reduction=self.loss_reduction,
        )
        self.force_loss_fn = nn.SmoothL1Loss(
            reduction=self.loss_reduction,
            beta=0.1 # testing now. shall be configurable later.
        )
        self.energy_mae_fn = nn.L1Loss(reduction="mean")
        self.force_mae_fn = nn.L1Loss(reduction="mean")
    
    def calc(self, feat, pred, model=None):
        y = feat.get_label(delta_learning=self.delta_learning, forces=True)
        self.batch_size = len(feat.name)
        self.natoms = feat.natoms.unsqueeze(1)
        self.calc_loss(y, pred, model)
        self.calc_mae(y, pred, model)
    
    def calc_loss(self, y, pred, model=None):
        energy_y, force_y = y
        energy_pred, force_pred = pred
        if self.normalize_label:
            energy_y = model.normalizer.transform(energy_y)
            # TODO: add transform for forces too.
            # force_a = model.normalizer.transform(force_a)
        if self.mode == "train":
            energy_loss = self.energy_loss_fn(energy_y, energy_pred)
            force_loss = self.force_loss_fn(force_y, force_pred)
        else:
            with torch.no_grad():
                energy_loss = self.energy_loss_fn(energy_y, energy_pred)
                force_loss = self.force_loss_fn(force_y, force_pred)
        self.loss = (self.energy_coeff * energy_loss) + (self.force_coeff * force_loss)
    
    def calc_mae(self, y, pred, model=None):
        with torch.no_grad():
            energy_y, force_y = y
            energy_pred, force_pred = pred
            if self.normalize_label:
                energy_pred = model.normalizer.inverse_transform(energy_pred)
                # TODO: add inverse transform for forces too.
                # force_pred = model.normalizer.inverse_transform(force_pred)
            self.mae = self.energy_mae_fn(energy_y, energy_pred)
            self.per_atom_mae = self.energy_mae_fn(energy_y / self.natoms, energy_pred / self.natoms)
            self.force_mae = self.force_mae_fn(force_y, force_pred)

    def update(self):
        self.loss = self.loss.detach().cpu().item()
        self.mae = self.mae.detach().cpu().item()
        self.per_atom_mae = self.per_atom_mae.detach().cpu().item()
        self.force_mae = self.force_mae.detach().cpu().item()
        if self.loss_reduction == "mean":
            self.loss = self.loss * self.batch_size
        self.loss_total += self.loss
        self.mae_total += self.mae * self.batch_size
        self.per_atom_mae_total += self.per_atom_mae * self.batch_size
        self.force_mae_total += self.force_mae * self.batch_size
        self.count += self.batch_size
    
    def reset(self):
        self.loss_total = 0.0
        self.mae_total = 0.0
        self.force_mae_total = 0.0
        self.per_atom_mae_total = 0.0
        self.count = 0
    
    def get_metrics(self):
        return {
            "loss": self.loss_total / self.count,
            "mae": self.mae_total / self.count,
            "force_mae": self.force_mae_total / self.count,
            "per_atom_mae": self.per_atom_mae_total / self.count
        }
    
    def run_global_sum(self, device=None):
        self.loss_total = global_sum_tensor(
            torch.tensor(self.loss_total, device=device)).item()
        self.mae_total = global_sum_tensor(
            torch.tensor(self.mae_total, device=device)).item()
        self.force_mae_total = global_sum_tensor(
            torch.tensor(self.force_mae_total, device=device)).item()
        self.per_atom_mae_total = global_sum_tensor(
            torch.tensor(self.per_atom_mae_total, device=device)).item()
        self.count = global_sum_tensor(
            torch.tensor(self.count, device=device)).item()
        
class PerAtomEnergyForceMetric(EnergyForceMetric): # assumes per-atom metrics needed
    def __init__(self, config=None, mode="train", **kwargs):
        super().__init__(config=config, mode=mode, **kwargs)
        self.energy_loss_fn = nn.SmoothL1Loss(
            reduction=self.loss_reduction,
            beta=0.01 # testing now. shall be configurable later.
        )
        self.force_loss_fn = nn.SmoothL1Loss(
            reduction="none",
            beta=0.1 # testing now. shall be configurable later.
        )
        
    # def calc_loss(self, y, pred, model=None):
    #     energy_y, force_y = y
    #     energy_pred, force_pred = pred
    #     if self.normalize_label:
    #         energy_y = model.normalizer.transform(energy_y)
    #         # TODO: add transform for forces too.
    #         # force_a = model.normalizer.transform(force_a)
    #     if self.mode == "train":
    #         energy_loss = self.energy_loss_fn(energy_y / self.natoms, energy_pred / self.natoms)
    #         force_loss = self.force_loss_fn(force_y, force_pred)
    #     else:
    #         with torch.no_grad():
    #             energy_loss = self.energy_loss_fn(energy_y / self.natoms, energy_pred / self.natoms)
    #             force_loss = self.force_loss_fn(force_y, force_pred)
    #     self.loss = (self.energy_coeff * energy_loss) + (self.force_coeff * force_loss)
        
    def calc_loss(self, y, pred, model=None):
        energy_y, force_y = y
        energy_pred, force_pred = pred
        if self.normalize_label:
            energy_y = model.normalizer.transform(energy_y)
            # TODO: add transform for forces too.
            # force_a = model.normalizer.transform(force_a)
        natoms = self.natoms.squeeze(1)
        mol_idx = torch.repeat_interleave(
            torch.arange(natoms.numel(), device=natoms.device),
            natoms
        )  # [N_atom]
        if self.mode == "train":
            energy_loss = self.energy_loss_fn(energy_y / self.natoms, energy_pred / self.natoms)
            force_loss_atom = self.force_loss_fn(force_y, force_pred).mean(dim=1)
            per_mol_force_loss = torch.zeros(
                natoms.numel(), device=force_y.device, dtype=force_y.dtype
            )
            per_mol_force_loss.scatter_add_(0, mol_idx, force_loss_atom)
            per_mol_force_loss = per_mol_force_loss / natoms
            force_loss = per_mol_force_loss.mean()
        else:
            with torch.no_grad():
                energy_loss = self.energy_loss_fn(energy_y / self.natoms, energy_pred / self.natoms)
                force_loss_atom = self.force_loss_fn(force_y, force_pred).mean(dim=1)
                per_mol_force_loss = torch.zeros(
                    natoms.numel(), device=force_y.device, dtype=force_y.dtype
                )
                per_mol_force_loss.scatter_add_(0, mol_idx, force_loss_atom)
                per_mol_force_loss = per_mol_force_loss / natoms
                force_loss = per_mol_force_loss.mean()
        self.loss = (self.energy_coeff * energy_loss) + (self.force_coeff * force_loss)
    