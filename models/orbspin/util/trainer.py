import abc
import os
import os.path
import warnings

import torch
from torch import nn
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR, StepLR

smoothL1 = nn.SmoothL1Loss(reduction="sum")
# smoothL1 = nn.SmoothL1Loss(reduction="mean")
mae = nn.L1Loss(reduction="sum")


def get_loss_fn(type, forces=False):
    if forces:
        if type in ["md17", "smoothL1"]:
            return loss_md17
        else:
            raise ValueError("Unknown loss function type")
    else:
        if type == "mse":
            return nn.MSELoss(reduction="sum")
        elif type in ["mae", "l1"]:
            return mae
        elif type == "smoothL1":
            return smoothL1
        else:
            raise ValueError("Unknown loss function type")


def loss_md17(y, pred):
    # ref: Supplementary Information for
    #      Informing geometric deep learning with electronic interactions to accelerate quantum 3 chemistry
    #      Zhuoran Qiao, et al., PNAS, 2022, Vol. 119, No. 31
    # y = (label, force)
    # pred = (label, force)
    c_E = 1.0
    c_F = 1000.0  # angstrom
    n_atoms = len(y[1])
    term1 = c_E * smoothL1(y[0], pred[0])
    term2 = c_F / (3 * n_atoms) * smoothL1(y[1], pred[1])
    return term1 + term2


def get_optimizer(model, config):
    if config.optimizer == "torch_adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=config.max_lr, eps=1e-4)
    else:
        raise NotImplementedError("Unsupported Optimizer: " + config.optimizer)
    return optimizer


def get_scheduler(optimizer, config):
    if config.lr_scheduler == "linear_warmup_cosine_annealing":
        assert config.warmup_epoch is not None
        assert config.warmup_epoch <= config.max_epoch
        warmup_linear_scheduler = LinearLR(
            optimizer,
            start_factor=1.0 / config.warmup_epoch,
            # start_factor = 0.5, # 0.5
            total_iters=config.warmup_epoch,
        )
        cos_scheduler = CosineAnnealingLR(
            optimizer, config.max_epoch - config.warmup_epoch
        )
        scheduler = SequentialLR(
            optimizer,
            schedulers=[warmup_linear_scheduler, cos_scheduler],
            milestones=[config.warmup_epoch],
        )
    elif config.lr_scheduler == "step_decay":
        assert config.step_size is not None
        assert config.gamma is not None
        scheduler = StepLR(optimizer, step_size=config.step_size, gamma=config.gamma)
    elif config.lr_scheduler == "cosine_annealing":
        scheduler = CosineAnnealingLR(optimizer, config.max_epoch)
    else:
        raise NotImplementedError("Unsupported LR Schedule: " + config.lr_scheduler)
    return scheduler
