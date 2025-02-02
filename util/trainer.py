import torch
import numpy as np

from sklearn.linear_model import LinearRegression

from util.utilities import save_on_master, count_params, Normalizer
from util.optim import get_optimizer, get_scheduler, get_metric_fn
import os

from ema_pytorch import EMA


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
        
        self.optimizer = get_optimizer(self.model, self.config.optim["optimizer"])
        self.scheduler = get_scheduler(self.optimizer, self.config.optim["lr_scheduler"])
        self.loss_fn = get_metric_fn(self.config.optim["loss_type"])
        self.mae_fn = get_metric_fn("mae")
        
        self.training_time = 0
        self.n_params = count_params(self.model)
        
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
        
        self.ema_model = None
        if self.config.optim["ema"]:
            self.ema_model = EMA(self.model, decay=self.config.optim["ema"]["decay"])
        
        self.distributed = False
        self.normalizer = None
    
    def to(self, device):
        self.model = self.model.to(device)
        self.device = device
        if self.ema_model is not None:
            self.ema_model.to(device)
    
    def train_epoch(self, loader):
        self.model.train()
        train_loss = 0
        train_mae = 0
        for batch in loader:
            self.optimizer.zero_grad()
            
            batch = batch.to(self.device)
            pred = self.model(batch)
            if self.normalizer is not None:
                pred = self.normalizer.inverse_transform(pred)
            y = batch.get_label()
            
            loss = self.loss_fn(y, pred)
            loss.backward()
            self.optimizer.step()
            with torch.no_grad():
                mae = self.mae_fn(y, pred)
            
            train_loss += loss.detach().cpu().item()
            train_mae += mae.detach().cpu().item()
            batch.detach()
            pred.detach()
            
            if self.ema_model is not None:
                self.ema_model.update()
        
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
                if self.normalizer is not None:
                    pred = self.normalizer.inverse_transform(pred)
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
        
    def fit_shifts(self, dataset):
        shifts_path = os.path.join(self.config.save_dir, "shifts.pth")
        if os.path.exists(shifts_path):
            return
        possible_elements = self.config.possible_elements
        X, y = self._prep_linear(dataset, possible_elements, self.config.charge_shift)
        
        if self.config.charge_shift:
            X_n_els, X_charges = X
            y = y
        else:
            X_n_els = X
            y = y
        
        shifts = {}
        
        if self.config.elementwise_shift:
            elementwise_linear = LinearRegression(fit_intercept=False)
            elementwise_linear.fit(X_n_els, y)
            shifts["elementwise_shift"] = torch.tensor(elementwise_linear.coef_, dtype=torch.float32)
            y -= elementwise_linear.predict(X_n_els)
        
        if self.config.charge_shift:
            max_q = np.max(X_charges)
            charge_shifts = torch.zeros(2 * max_q + 1)
            for q in range(-max_q, max_q + 1):
                mask = X_charges == q
                if mask.any():
                    charge_shifts[q] = torch.mean(y[mask])
            shifts["charge_shift"] = charge_shifts
        
        torch.save(shifts, shifts_path)
        
        if self.config.normalize_label:
            mean = np.mean(y)
            std = np.std(y)
            self.normalizer = Normalizer(mean, std)
    
    def _prep_linear(self, dataset, p_els, charge_shift=False):
        """p_els = possible elements"""
        
        n_mols = len(dataset)
        mol_n_els = []
        labels = []
        charges = []
        
        for i in range(n_mols):
            mol_feat = dataset[i]
            atomic_numbers = mol_feat.atomic_numbers
            label = mol_feat.get_label().item()
            labels.append(label)
            n_els = []
            for el in p_els:
                n_el = np.sum(atomic_numbers == el)
                n_els.append(n_el)
            if charge_shift:
                charges.append(mol_feat.charge)
            mol_n_els.append(n_els)
        
        if charge_shift:
            return ((np.array(mol_n_els), np.array(charges)), np.array(labels))
        else:
            return (np.array(mol_n_els), np.array(labels))
    
    def load_shifts(self, path=None):
        if path is None:
            path = os.path.join(self.config.save_dir, "shifts.pth")
        shifts = torch.load(path)
        if "elementwise_shift" in shifts and self.config.elementwise_shift:
            self.model.load_elementwise_shift(shifts["elementwise_shift"])
        if "charge_shift" in shifts and self.config.charge_shift:
            self.model.load_charge_shift(shifts["charge_shift"])
    
    def save_checkpoint(self, save_dir):
        checkpoint = {
            "epoch": self.epoch,
            "model_state_dict": self.model.cpu().state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "training_time": self.training_time,
            "n_params": self.n_params,
            "normalizer": self.normalizer,
        }
        save_on_master(checkpoint, os.path.join(save_dir, f"checkpoint.pth"))
        self.model = self.model.to(self.device)

