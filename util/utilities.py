import logging

import operator
from functools import reduce
import torch
import torch.distributed as dist

def get_world_size():
    if not dist.is_available() or not dist.is_initialized():
        return 1
    return dist.get_world_size()

def get_rank():
    if not dist.is_available() or not dist.is_initialized():
        return 0
    return dist.get_rank()

def is_main_process():
    return get_rank() == 0

def save_on_master(*args, **kwargs):
    if is_main_process():
        torch.save(*args, **kwargs)

def get_unit_conversion(unit_in, unit_out):
    base_conversion_dict = {
        "hartree": {"mhartree": 1000.0, 
                    "chartree": 100.0,
                    "meV": 27211.396641308, 
                    "kcal/mol": 627.503,
                    "eV": 27.211396641308},
        "elementary_charge*bohr": {"mdebye": 2541.74627628,
                                   "debye": 2541.74627628 / 1000.0},
        "kcal/mol/angstrom": {"kcal/mol/bohr": 0.529177, 
                              "hartree/bohr": 0.529177 / 627.503, 
                              "mhartree/bohr": 0.529177 * 1000.0 / 627.503,
                              "mhartree/angstrom": 1000.0 / 627.503,
                              "chartree/angstrom": 100.0 / 627.503,
                              "meV/angstrom": 43.36,
                              "meV/bohr": 43.36 * 0.529177},
        "bohr": {"angstrom": 0.529177},
    }

    base_unit_in, base_unit_out = None, None
    for base_unit, conversions in base_conversion_dict.items():
        if unit_in in conversions or unit_in == base_unit:
            base_unit_in = base_unit
        if unit_out in conversions or unit_out == base_unit:
            base_unit_out = base_unit

    if base_unit_in is None:
        raise ValueError(f"Unit '{unit_in}' is not supported.")
    if base_unit_out is None:
        raise ValueError(f"Unit '{unit_out}' is not supported.")
    if base_unit_in != base_unit_out:
        raise ValueError(f"Cannot convert between '{unit_in}' and '{unit_out}'. They belong to different physical quantities.")
    
    to_base = 1.0 if unit_in == base_unit_in else 1 / base_conversion_dict[base_unit_in][unit_in]
    from_base = 1.0 if unit_out == base_unit_out else base_conversion_dict[base_unit_out][unit_out]

    return to_base * from_base

class Logger:
    def __init__(
        self,
        name,
        log_path=None,
        quiet=False,
        debug=False,
    ):
        self.quiet = quiet
        self.debug = debug

        self.logger = logging.getLogger(name)
        self.logger.propagate = False  # Prevents log duplication (for NequIP)
        self.logger.setLevel(logging.INFO)
        formatter = logging.Formatter("%(message)s")

        if not debug:
            file_handler = logging.FileHandler(log_path)
            file_handler.setLevel(logging.INFO)
            file_handler.setFormatter(formatter)
            self.logger.addHandler(file_handler)
        elif not quiet and is_main_process():
            print("###############################################################")
            print("###############################################################")
            print("###                                                         ###")
            print("###    CURRENTLY IN DEBUG MODE. NO LOGGING WILL BE DONE.    ###")
            print("###                                                         ###")
            print("###############################################################")
            print("###############################################################")

    def log(self, *arg):
        if self.quiet or not is_main_process():
            return
        
        res = ""
        for a in arg:
            res += str(a) + " "

        if not self.debug:
            self.logger.info(res)
        print(res)

            
class TrainLogger(Logger):
    def __init__(
        self,
        name,
        log_path=None,
        quiet=False,
        debug=False,
        use_wandb=False,
        entity_name=None,
        project_name=None,
        run_name=None,
        wandb_config=None,
        loss_type=None,
        in_unit=None,
        out_units=None,
    ):
        super().__init__(name, log_path=log_path, quiet=quiet, debug=debug)
        self.use_wandb = use_wandb and (not debug) and is_main_process()
        if self.use_wandb:
            import wandb
            self.wandb_run = wandb.init(
                project=project_name,
                name=run_name,
                config=wandb_config,
                entity=entity_name,
            )

        self.loss_type = loss_type
        self.in_unit = in_unit
        self.out_units = out_units
        self.epoch = 0
        
    def update_epoch(self, epoch):
        self.epoch = epoch
        self.log("Epoch ", epoch)
        
    def log_result(
        self,
        name,
        loss,
        mae=None,
    ):
        log_str = "{} Loss ({}): {:.7f}, ".format(name, self.loss_type, loss)
        if mae is not None:
            maes = [
                mae * get_unit_conversion(self.in_unit, out_unit)
                for out_unit in self.out_units
            ]
            log_str += "{} MAE: ".format(name)
            log_str += " ".join([
                "{:.4f} {},".format(_mae, _unit)
                for _mae, _unit in zip(maes, self.out_units)
            ])
        self.log(log_str)
        if self.use_wandb and not self.debug and is_main_process():
            self.wandb_run.log({
                "epoch": self.epoch,
                "{} Loss ({})".format(name, self.loss_type): loss,
                "{} MAE (meV): ".format(name): mae * get_unit_conversion(self.in_unit, "meV"),
            }, step=self.epoch, commit=False)


def count_params(model):
    return sum(p.numel() for p in model.parameters())
