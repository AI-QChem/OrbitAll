import torch
import numpy as np

from sklearn.linear_model import LinearRegression

from .utilities import (
    save_on_master,
    TrainLogger,
    get_unit_conversion,
    is_main_process
)
from .optim import get_optimizer, get_scheduler, get_metric_fn
import os
from timeit import default_timer

from ema_pytorch import EMA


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

        # TODO: add distributed training
        # if args.distributed:  
        #     self.distribute(args.local_rank)
        self.reduction = "mean"
        if "loss_reduction" in self.config.optim:
            assert self.config.optim["loss_reduction"] in ["mean", "sum"]
            self.reduction = self.config.optim["loss_reduction"]
    
        self.optimizer = get_optimizer(self.model, self.config.optim["optimizer"])
        self.scheduler = get_scheduler(self.optimizer, self.config.optim["lr_scheduler"])
        self.loss_fn = get_metric_fn(self.config.optim["loss_type"], reduction=self.reduction)
        self.mae_fn = get_metric_fn("mae", reduction=self.reduction)
        
        self.epoch = 0 # number of epochs
        self.val_loss = 0
        self.n_steps = 0 # number of batches
        self.training_time = 0
        
        if args.load_checkpoint:
            assert args.checkpoint_dir is not None, "checkpoint_dir is not set."
            if os.path.exists(args.checkpoint_dir):
                checkpoint = torch.load(args.checkpoint_dir)
                self.model.load_state_dict(checkpoint["model_state_dict"], strict=False)
                self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
                self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
                self.load_state_dict(checkpoint["trainer_state_dict"])
            
        if args.load_pretrained:
            assert args.pretrained_dir is not None, "pretrained_dir is not set."
            checkpoint = torch.load(args.pretrained_dir)
            self.model.load_state_dict(checkpoint["model_state_dict"], strict=False)
        
        self.ema_model = None
        if "ema" in self.config.optim:
            self.ema_model = EMA(self.model, beta=self.config.optim["ema"]["decay"])
        
        self.distributed = False
        self.stop_training = False
        self.delta_learning = self.config.delta_learning
        
        self.max_gradient_norm = None
        if "max_gradient_norm" in self.config.optim:
            self.max_gradient_norm = self.config.optim["max_gradient_norm"]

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
        
        self.stopping_conditions = None
        if "stopping_conditions" in self.config.optim:
            self.stopping_conditions = self.config.optim["stopping_conditions"]
        
        self.ES_patience = self.config.optim.get("early_stopping_patience", None)
        self.ES_delta = self.config.optim.get("early_stopping_delta_MAE_meV", None) 
        if self.ES_patience is None or self.ES_delta is None:
            print("\n Using default early stopping parameters: patience=10, delta=0.5 meV\n")
            self.ES_patience = 50
            self.ES_delta = 0.5
        self.min_val_mae = float("inf")

        self.train_loader = None
        self.val_loaders = []
        self.test_loaders = []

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
        
    
    def register_loader(self, loader, mode="train"):
        if mode == "train":
            self.train_loader = loader
        elif mode == "val":
            self.val_loaders.append(loader)
        elif mode == "test":
            self.test_loaders.append(loader)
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
    
    def train_epoch(self, loader=None, log=True):
        if loader is None:
            loader = self.train_loader
        
        t1 = default_timer()
        
        self.logger.update_epoch(self.epoch)
        
        self.model.train()
        train_loss = 0
        train_mae = 0
        for batch in loader:
            self.optimizer.zero_grad()
            
            batch = batch.to(self.device)
            pred = self.model(batch)
            y = batch.get_label(delta_learning=self.delta_learning)
            if self.config.normalize_label:
                y = self.model.normalizer.transform(y)
                
            loss = self.loss_fn(y, pred)

            if torch.isnan(loss):
                self.retrain_due_to_nan_loss = True
                print("\n" + "!"*10 + "Loss is NaN. Retraining" + "!"*10 + "\n")
                break
        
            with torch.no_grad():
                y_mae = self.model.normalizer.inverse_transform(y) if self.config.normalize_label else y
                pred_mae = self.model.normalizer.inverse_transform(pred) if self.config.normalize_label else pred
                mae = self.mae_fn(y_mae, pred_mae)
            loss.backward()
            if self.max_gradient_norm is not None:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.max_gradient_norm
                )
            self.optimizer.step()
            
            loss = loss.detach().cpu().item()
            mae = mae.detach().cpu().item()
            if self.reduction == "mean":
                batch_size = len(batch.name)
                loss *= batch_size
                mae *= batch_size
            train_loss += loss
            train_mae += mae
            batch.detach()
            pred.detach()
            
            if self.ema_model is not None:
                self.ema_model.update()
            
            self.step("batch")
            if self.stop_training:
                return train_loss, train_mae
        
        if log:
            self.logger.log_result(
                "train",
                train_loss / len(loader.dataset),
                mae=train_mae / len(loader.dataset),
            )
        
        self.step("epoch")
        
        train_time = default_timer() - t1
        self.training_time += train_time
        self.save_checkpoint(os.path.join(self.config.save_dir, "checkpoint.pth"))
        if log:
            self.logger.log("Step Time: {:.3f}\n".format(train_time))
        
        return train_loss, train_mae
    
    def evaluate(self, loader=None, mode="val", log=True):
        if loader is None:
            raise ValueError(f"Loader is not given. Please give a loader.")
        
        self.model.eval()
        eval_loss = 0
        eval_mae = 0
        for batch in loader:
            batch = batch.to(self.device)
            with torch.no_grad():
                pred = self.model(batch)
                y = batch.get_label(delta_learning=self.delta_learning)
                if self.config.normalize_label:
                    y = self.model.normalizer.transform(y)
                loss = self.loss_fn(y, pred)

                y_mae = self.model.normalizer.inverse_transform(y) if self.config.normalize_label else y
                pred_mae = self.model.normalizer.inverse_transform(pred) if self.config.normalize_label else pred
                mae = self.mae_fn(y_mae, pred_mae)
                
            loss = loss.detach().cpu().item()
            mae = mae.detach().cpu().item()
            if self.reduction == "mean":
                batch_size = len(batch.name)
                loss *= batch_size
                mae *= batch_size
            eval_loss += loss
            eval_mae += mae
            y.detach()
            pred.detach()
        
        if log:
            self.logger.log_result(
                loader.dataset.name,
                eval_loss / len(loader.dataset),
                mae=eval_mae / len(loader.dataset),
            )
        return eval_loss, eval_mae
    
    def evaluate_multiple_loaders(self, loaders, mode="val", log=True):
        eval_loss_total = 0
        eval_mae_total = 0
        eval_size = 0
        for loader in loaders:
            eval_loss, eval_mae = self.evaluate(loader, mode=mode, log=log)
            eval_loss_total += eval_loss
            eval_mae_total += eval_mae
            eval_size += len(loader.dataset)
        
        self.val_loss = eval_loss_total
        self.val_mae = eval_mae_total / eval_size * get_unit_conversion(self.config.data["output_unit"], "meV")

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
        
        if log:
            self.logger.log_result(
                f"{mode}_all",
                eval_loss_total / eval_size,
                mae=eval_mae_total / eval_size,
            )
        return eval_loss_total, eval_mae_total
    
    # def distribute(self, local_rank):
    #     self.model = torch.nn.parallel.DistributedDataParallel(
    #         self.model,
    #         device_ids=[local_rank],
    #         output_device=local_rank,
    #         find_unused_parameters=False,
    #     )
    #     self.distributed = True
        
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
        
        shifts = {"unit": self.config.data["output_unit"]}
        
        if self.config.elementwise_shift:
            elementwise_linear = LinearRegression(fit_intercept=False)
            elementwise_linear.fit(X_n_els, y)
            shifts["elementwise_shift"] = {
                "shifts": torch.tensor(elementwise_linear.coef_, dtype=torch.float32),
                "elements": possible_elements,
                "reduction": "sum" # TODO: add other reductions
            }
            y -= elementwise_linear.predict(X_n_els)
        
        y = torch.from_numpy(y)
        if self.config.charge_shift:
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
            y -= charge_shifts[X_charges + max_q]
        
        if self.config.normalize_label:
            mean = torch.mean(y)
            std = torch.std(y)
            shifts["normalizer"] = {
                "post_shift_mean": mean,
                "post_shift_std": std
            }
        
        torch.save(shifts, shifts_path)
    
    def _prep_linear(self, dataset, p_els, charge_shift=False):
        """p_els = possible elements"""
        
        n_mols = len(dataset)
        mol_n_els = []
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
        
        if charge_shift:
            return ((np.array(mol_n_els), np.array(charges)), np.array(labels))
        else:
            return (np.array(mol_n_els), np.array(labels))
    
    def load_shifts(self, path=None):
        if path is None:
            path = os.path.join(self.config.save_dir, "shifts.pth")
        shifts = torch.load(path)
        scale = get_unit_conversion(shifts["unit"], self.config.data["output_unit"])
        if "normalizer" in shifts:
            if "normalize_label" in self.config and self.config.normalize_label:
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
        if "charge_shift" in shifts and self.config.charge_shift:
            self.model.load_charge_shift(
                shifts["charge_shift"]["max_charge"],
                shifts["charge_shift"]["shifts"] * scale
            )
    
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
        
        if step == val_unit:
            self.count_for_val_step += 1
        if step == sched_unit:
            self.count_for_scheduler_step += 1
        
        # Trigger validation when the count matches val_every
        if self.count_for_val_step == n_val_steps:
            self.count_for_val_step = 0
            self.evaluate_multiple_loaders(self.val_loaders, mode="val", log=True)
            
        # Trigger scheduler step when the count matches step_scheduler_every
        if self.count_for_scheduler_step == n_sched_steps:
            self.count_for_scheduler_step = 0
            if self.notify_scheduler == "none":
                self.scheduler.step()
            elif self.notify_scheduler == "epoch":
                self.scheduler.step(self.epoch)
            elif self.notify_scheduler == "val_loss":
                self.scheduler.step(self.val_loss)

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
    
    def save_checkpoint(self, filepath):
        checkpoint = {
            "epoch": self.epoch,
            "model_state_dict": self.model.cpu().state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "trainer_state_dict": self.state_dict(),
        }
        save_on_master(checkpoint, filepath)
        self.model = self.model.to(self.device)
    
    def state_dict(self):
        return {
            "epoch": self.epoch,
            "n_steps": self.n_steps,
            "training_time": self.training_time,
            "n_params": self.n_params,
            "val_loss": self.val_loss,
            "min_val_loss": self.min_val_loss,
            "count_for_scheduler_step": self.count_for_scheduler_step,
            "count_for_val_step": self.count_for_val_step,
            "delta_learning": self.delta_learning,
        }
    
    def load_state_dict(self, state_dict):
        self.epoch = state_dict["epoch"]
        self.n_steps = state_dict["n_steps"]
        self.training_time = state_dict["training_time"]
        # self.n_params = state_dict["n_params"]
        self.val_loss = state_dict["val_loss"]
        self.min_val_loss = state_dict["min_val_loss"]
        self.count_for_scheduler_step = state_dict["count_for_scheduler_step"]
        self.count_for_val_step = state_dict["count_for_val_step"]
        self.delta_learning = state_dict["delta_learning"]
    
    @property
    def lr(self):
        return self.optimizer.param_groups[0]["lr"]

    @property
    def n_params(self):
        return sum(p.numel() for p in self.model.parameters())