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

conversion_dict = {
        "hartree": {
            "mhartree": 1000.0,
            "mev": 27211.396641308,
            "kcal/mol": 627.503,
            "ev": 27.211396641308
        },
        "mhartree": {
            "mev": 27.211396641308,
            "kcal/mol": 0.627503,
            "hartree": 0.001,
            "ev": 0.027211396641308
        },
        "kcal/mol": {
            "hartree": 1 / 627.503,
            "mhartree": 1000.0,
        },
        "ev": {
            "hartree": 1 / 27.211396641308,
            "mhartree": 1 / 27.211396641308 * 1000.0,
            "kcal/mol": 23.06054,
            "mev": 1000.0,
        },
        "mev": {
            "hartree": 1 / 27.211396641308,
            "mhartree": 1 / 27.211396641308 * 1000.0,
            "kcal/mol": 23.06054,
            "ev": 1.0,
        },
        "debye": {
            "mdebye": 1000.0
        },
        "elementary_charge*bohr": {
            "mdebye": 2541.74627628,
            "debye": 2.54174627628
        },
        "hartree/bohr": {
            "kcal/mol/bohr": 627.503,
            "mhartree/bohr": 1000.0
        },
        "mhartree/bohr": {
            "kcal/mol/a": 0.001 * 0.529177,
            "mev/a": 51.422086190832,
        },
        "kcal/mol/angstrom": {
            "kcal/mol/bohr": 0.529177,
            "hartree/bohr": 0.529177 / 627.503,
        },
        "bohr": {
            "angstrom": 0.529177
        },
        "angstrom": {
            "bohr": 1 / 0.529177
        },
    }

def get_unit_conversion(unit_in, unit_out):
    if unit_in == unit_out:
        return 1.0
    try:
        scale = conversion_dict[unit_in.lower()][unit_out.lower()]
        return scale
    except KeyError:
        print("Unsupported unit: ", unit_in)
        raise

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
        self.use_wandb = use_wandb
        if use_wandb and not debug and is_main_process():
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
