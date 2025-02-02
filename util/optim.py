import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import (
    LinearLR,
    CosineAnnealingLR,
    StepLR,
    SequentialLR,
    ReduceLROnPlateau,
    ExponentialLR,
)
import numpy as np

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
        warmup_epoch = config.pop("warmup_epoch")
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
    elif scheduler_name == "step_decay":
        step_size = config.pop("step_size")
        scheduler = StepLR(optimizer, step_size, **config)
    elif scheduler_name == "cosine_annealing":
        max_epoch = config.pop("max_epoch")
        scheduler = CosineAnnealingLR(optimizer, max_epoch, **config)
    elif scheduler_name == "reduce_lr_on_plateau":
        scheduler = ReduceLROnPlateau(optimizer, **config)
    elif scheduler_name == "linear_warmup_exponential_decay":
        max_epoch = config.pop("max_epoch")
        warmup_epoch = config.pop("warmup_epoch")
        gamma = config.pop("gamma")
        assert warmup_epoch <= max_epoch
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

def rmse(y, pred):
    N = len(y)
    return torch.norm(y - pred) / np.sqrt(N)

def get_metric_fn(type):
    type = type.lower()
    if type in ["l1", "mae"]:
        return nn.L1Loss(reduction="sum")
    elif type == "mse":
        return nn.MSELoss(reduction="sum")
    elif type == "smoothl1":
        return nn.SmoothL1Loss(reduction="sum")
    elif type == "rmse":
        return rmse
    else:
        raise ValueError(f"Invalid metric type: {type}")
    
