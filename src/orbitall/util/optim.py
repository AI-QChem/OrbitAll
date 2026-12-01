import torch
import torch.nn as nn
from torch.nn import functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import (
    LinearLR,
    CosineAnnealingLR,
    StepLR,
    SequentialLR,
    ReduceLROnPlateau,
    ExponentialLR,
    CosineAnnealingWarmRestarts,
)
import numpy as np

class EnergyForceLoss(nn.Module):
    def __init__(self, energy_coeff=1.0, force_coeff=1.0, reduction="mean"):
        super().__init__()
        if energy_coeff is None:
            self.energy_coeff = 1.0
        else:
            self.energy_coeff = energy_coeff
        if force_coeff is None:
            self.force_coeff = 1.0
        else:
            self.force_coeff = force_coeff
        self.reduction = reduction

    def forward(self, a, b):
        energy_a, force_a = a
        energy_b, force_b = b
        energy_loss = F.smooth_l1_loss(energy_a, energy_b, reduction=self.reduction)
        force_loss = F.smooth_l1_loss(force_a, force_b, reduction=self.reduction)
        return (self.energy_coeff * energy_loss) + (self.force_coeff * force_loss)

class EnergyForceMAE(nn.Module):
    def __init__(self, reduction="mean"):
        super().__init__()
        self.reduction = reduction

    def forward(self, a, b):
        energy_a, force_a = a
        energy_b, force_b = b
        energy_mae = F.l1_loss(energy_a, energy_b, reduction=self.reduction)
        force_mae = F.l1_loss(force_a, force_b, reduction=self.reduction)
        return energy_mae, force_mae

def get_optimizer(model, config):
    optimizer_name = config.pop("name").lower()
    if optimizer_name in ["torch_adam", "adam"]:
        optimizer = optim.Adam(model.parameters(), **config)
    elif optimizer_name in ["torch_adamw", "adamw"]:
        optimizer = optim.AdamW(model.parameters(), **config)
    else:
        raise NotImplementedError("Unsupported Optimizer: " + config["optimizer"])
    return optimizer

def get_warmup_linear_scheduler(optimizer, config):
    warmup_epoch = config.pop("warmup_epoch")
    start_factor = config["start_factor"] if ("start_factor" in config) else 1.0 / warmup_epoch
    return LinearLR(
        optimizer,
        total_iters=warmup_epoch,
        start_factor=start_factor)

def get_scheduler(optimizer, config):
    scheduler_name = config.pop("name").lower()
    if scheduler_name == "linear_warmup_cosine_annealing":
        max_epoch = config.pop("max_epoch")
        warmup_epoch = config["warmup_epoch"]
        assert warmup_epoch <= max_epoch
        eta_min = config["eta_min"] if ("eta_min" in config) else 0.0
        warmup_linear_scheduler = get_warmup_linear_scheduler(optimizer, config)
        cos_scheduler = CosineAnnealingLR(
            optimizer, max_epoch - warmup_epoch, eta_min=eta_min
        )
        scheduler = SequentialLR(
            optimizer,
            schedulers=[warmup_linear_scheduler, cos_scheduler],
            milestones=[warmup_epoch],
        )
    elif scheduler_name == "linear_warmup_cosine_annealing_restart":
        warmup_epoch = config["warmup_epoch"]

        # restart scheduler params
        T_0 = config.pop("T_0")
        T_mult = config.pop("T_mult", 1)
        eta_min = config.pop("eta_min", 0.0)

        warmup_linear_scheduler = get_warmup_linear_scheduler(optimizer, config)
        cos_restart_scheduler = CosineAnnealingWarmRestarts(
            optimizer,
            T_0=T_0,
            T_mult=T_mult,
            eta_min=eta_min,
        )
        scheduler = SequentialLR(
            optimizer,
            schedulers=[warmup_linear_scheduler, cos_restart_scheduler],
            milestones=[warmup_epoch],
        )

    elif scheduler_name == "step_decay":
        step_size = config.pop("step_size")
        scheduler = StepLR(optimizer, step_size, **config)
    elif scheduler_name == "cosine_annealing":
        max_epoch = config.pop("max_epoch")
        scheduler = CosineAnnealingLR(optimizer, max_epoch, **config)
    elif scheduler_name == "reduce_lr_on_plateau":
        scheduler = ReduceLROnPlateau(optimizer, **config)
    elif scheduler_name == "linear_warmup_exponential_decay":
        warmup_epoch = config["warmup_epoch"]
        gamma = config.pop("gamma")
        warmup_linear_scheduler = get_warmup_linear_scheduler(optimizer, config)
        exp_scheduler = ExponentialLR(optimizer, gamma=gamma)
        scheduler = SequentialLR(
            optimizer,
            schedulers=[warmup_linear_scheduler, exp_scheduler],
            milestones=[warmup_epoch],
        )
    elif scheduler_name == "exponential_decay":
        gamma = config.pop("gamma")
        scheduler = ExponentialLR(optimizer, gamma=gamma)
    else:
        raise NotImplementedError("Unsupported LR Schedule: " + config["name"])
    return scheduler

def get_loss_fn(type, reduction="mean"):
    type = type.lower()
    if type in ["l1", "mae"]:
        return nn.L1Loss(reduction=reduction)
    elif type == "mse":
        return nn.MSELoss(reduction=reduction)
    elif type == "smoothl1":
        return nn.SmoothL1Loss(reduction=reduction)
    elif type == "rmse":
        def rmse(y, pred):
            N = len(y)
            return torch.norm(y - pred) / np.sqrt(N)
        return rmse
    else:
        raise ValueError(f"Invalid metric type: {type}")

def get_mae_fn(type, reduction="mean"):
    type = type.lower()
    if type == "scalar":
        return nn.L1Loss(reduction=reduction)
    else:
        raise ValueError(f"Invalid metric type: {type}")