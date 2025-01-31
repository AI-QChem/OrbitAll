import torch
import torch.nn as nn

from util.utilities import save_on_master
import os


class MolTrainer:
    """
    Trains a model with given config.
    """
    
    def __init__(
        self,
        model,
        args,
    ):
        self.config = args
        self.epoch = 0
        
        self.model = model
        self.optim_config = args.optim
        
        self.optimizer = get_optimizer(self.model, self.optim_config)
        self.scheduler = get_scheduler(self.optimizer, self.optim_config)
        self.loss_fn = get_metric_fn(self.optim_config.loss_type)
        self.mae_fn = get_metric_fn("mae")
        
        if args.load_checkpoint:
            assert args.checkpoint_dir is not None, "checkpoint_dir is not set."
            checkpoint = torch.load(args.checkpoint_dir)
            self.model.load_state_dict(checkpoint["model_state_dict"], strict=False)
            self.epoch = checkpoint["epoch"] + 1
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            
        if args.load_pretrained:
            assert args.pretrained_dir is not None, "pretrained_dir is not set."
            checkpoint = torch.load(args.pretrained_dir)
            self.model.load_state_dict(checkpoint["model_state_dict"], strict=False)
        
        self.distributed = False
        
    
    def to(self, device):
        self.model = self.model.to(device)
        self.device = device
    
    def train_epoch(self, loader):
        self.model.train()
        train_loss = 0
        train_mae = 0
        for batch in loader:
            self.optimizer.zero_grad()
            
            batch = batch.to(self.device)
            pred = self.model(batch)
            y = batch.get_label()
            
            loss = self.loss_fn(y, pred)
            loss.backward()
            self.optimizer.step()
            with torch.no_grad():
                mae = self.mae_fn(y, pred)
            
            train_loss += loss.detach().cpu().item()
            train_mae += mae.detach().cpu().item()
            y.detach()
            pred.detach()
        
        self.scheduler.step(self.epoch)
        self.epoch += 1
        
        return train_loss, train_mae
    
    def evaluate(self, loader):
        self.model.eval()
        eval_loss = 0
        eval_mae = 0
        for batch in loader:
            batch = batch.to(self.device)
            with torch.no_grad():
                pred = self.model(batch)
                y = batch.get_label()
                loss = self.loss_fn(y, pred)
                mae = self.mae_fn(y, pred)
                
            eval_loss += loss.detach().cpu().item()
            eval_mae += mae.detach().cpu().item()
            y.detach()
            pred.detach()
        
        return eval_loss, eval_mae
    
    def distribute(self, local_rank):
        self.model = torch.nn.parallel.DistributedDataParallel(
            self.model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=False,
        )
        self.distributed = True
        
    def fit_elementwise_shift(self):
        if os.path.exists(os.path.join(self.config.save_dir, "elementwise_shift.pth")):
            return
        # TODO: Fit elementwise shift
    
    def fit_charge_shift(self):
        if os.path.exists(os.path.join(self.config.save_dir, "charge_shift.pth")):
            return
        # TODO: Fit charge shift
    
    def load_elementwise_shift(self, path=None):
        if path is None:
            path = os.path.join(self.config.save_dir, "elementwise_shift.pth")
        self.model.load_elementwise_shift(torch.load(path))
    
    def load_charge_shift(self, path=None):
        if path is None:
            path = os.path.join(self.config.save_dir, "charge_shift.pth")
        self.model.load_charge_shift(torch.load(path))
    
    def save_checkpoint(self, save_dir):
        checkpoint = {
            "epoch": self.epoch,
            "model_state_dict": self.model.cpu().state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
        }
        save_on_master(checkpoint, os.path.join(save_dir, f"checkpoint.pth"))
        self.model = self.model.to(self.device)

def get_optimizer(model, config):
    pass

def get_scheduler(optimizer, config):
    pass

def get_metric_fn(type):
    type = type.lower()
    if type in ["l1", "mae"]:
        return nn.L1Loss(reduction="sum")
    elif type == "mse":
        return nn.MSELoss(reduction="sum")
    elif type == "smoothl1":
        return nn.SmoothL1Loss(reduction="sum")
    else:
        raise ValueError(f"Invalid metric type: {type}")