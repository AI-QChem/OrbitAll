import torch
import torch.nn as nn
import os
import json
from argparse import Namespace

from torch_scatter import scatter

from .shifts import ElementShift, ChargeShift, Normalizer
from util.utilities import get_unit_conversion
from util.models import get_model

class ModelWrapper(nn.Module):
    def __init__(self, kwargs={}):
        super(ModelWrapper, self).__init__()
        kwargs.pop("name", None)  # Remove model name from the model config
        self.model_config = {
            "name": kwargs.pop("model_name", None),
            "elementwise_shift": kwargs.pop("elementwise_shift", None),
            "charge_shift": kwargs.pop("charge_shift", None),
            "freeze_shifts": kwargs.pop("freeze_shifts", None),
            "normalize_label": kwargs.pop("normalize_label", None),
        }

        self.elementwise_shift_reduction = "sum"
        self.elementwise_shift = ElementShift(freeze=self.model_config["freeze_shifts"]) if self.model_config["elementwise_shift"] else None

        self.max_charge = 3 # Default max charge allowing for -3 to 3
        self.charge_shift = ChargeShift(max_charge=self.max_charge, freeze=self.model_config["freeze_shifts"]) if self.model_config["charge_shift"] else None

        self.normalizer = Normalizer(torch.tensor(0.0), torch.tensor(1.0)) if self.model_config["normalize_label"] else None
        
    def forward(self, batch):
        pred = self._forward_batch_to_model(batch)
        if self.model_config["charge_shift"]:
            shift_c = self.charge_shift(batch.charge)
            pred += shift_c if not self.model_config["normalize_label"] else shift_c / (self.normalizer.std  + self.normalizer.eps)
        if self.model_config["elementwise_shift"]:
            shift_e = self.elementwise_shift(batch.z)
            shift_e = scatter(shift_e, batch.batch, dim=0, reduce=self.elementwise_shift_reduction)
            pred += shift_e if not self.model_config["normalize_label"] else shift_e / (self.normalizer.std + self.normalizer.eps)
        return pred
    
    def _forward_batch_to_model(self, batch):
        raise NotImplementedError("Subclass must implement forward method")
    
    def load_elementwise_shift(self, elements, shifts, reduction="sum"):
        if self.elementwise_shift is None:
            self.elementwise_shift = ElementShift(freeze=self.model_config["freeze_shifts"])
            self.model_config["elementwise_shift"] = True
        pretrained = torch.zeros_like(self.elementwise_shift.shifts.weight, dtype=torch.float64).squeeze()
        pretrained[elements] = shifts.double()
        self.elementwise_shift.shifts.load_state_dict({"weight": pretrained.unsqueeze(1)})
        self.elementwise_shift_reduction = reduction
        
    def load_charge_shift(self, max_charge, shifts):
        assert max_charge <= self.max_charge, f"Max charge {max_charge} exceeds limit {self.max_charge}"
        if self.charge_shift is None:
            self.charge_shift = ChargeShift(max_charge=self.max_charge, freeze=self.model_config["freeze_shifts"])
            self.model_config["charge_shift"] = True
        pretrained = torch.zeros(2 * self.max_charge + 1, dtype=torch.float64)
        pretrained[self.max_charge - max_charge : self.max_charge - max_charge + len(shifts)] = shifts
        self.charge_shift.shifts.load_state_dict({"weight": pretrained.unsqueeze(1)})

    def load_normalizer(self, mean, std):
        self.normalizer = Normalizer(mean, std)
        self.model_config["normalize_label"] = True
    
    @staticmethod
    def from_dir(cp_dir, file="best_model.pth", config_path=None):
        """
        Load a model from a directory. !!! Load folder, not file !!!
        """
        if config_path is None:
            config_path = os.path.join(cp_dir, "config.json")
        config = Namespace(**json.load(open(config_path)))
        model = get_model(config)
        if os.path.exists(os.path.join(cp_dir, "shifts.pth")):
            shifts = torch.load(os.path.join(cp_dir, "shifts.pth"))
            scale = get_unit_conversion(shifts["unit"], config.data["output_unit"])
            if "normalizer" in shifts:
                if "normalize_label" in config and config.normalize_label:
                    model.load_normalizer(
                        shifts["normalizer"]["post_shift_mean"] * scale,
                        shifts["normalizer"]["post_shift_std"] * scale
                    )
            if "elementwise_shift" in shifts and config.elementwise_shift:
                model.load_elementwise_shift(
                    shifts["elementwise_shift"]["elements"],
                    shifts["elementwise_shift"]["shifts"] * scale,
                    reduction=shifts["elementwise_shift"]["reduction"]
                )
            if "charge_shift" in shifts and config.charge_shift:
                model.load_charge_shift(
                    model.max_charge,
                    shifts["charge_shift"]["shifts"] * scale
                )
        model.load_state_dict(torch.load(os.path.join(cp_dir, file))["model_state_dict"])
        return model

class DimeNetPlusPlusWrapper(ModelWrapper):
    def __init__(self, **kwargs):
        from .geom3D.models.DimeNetPlusPlus import DimeNetPlusPlus
        super(DimeNetPlusPlusWrapper, self).__init__(kwargs)
        self.model = DimeNetPlusPlus(**kwargs)

    def _forward_batch_to_model(self, data):
        return self.model(
            data.z,
            data.pos,
            data.batch,
            edge_index=data.edge_index,
            Q=data.charge,
            S=data.spin,
        )

class SchNetWrapper(ModelWrapper):
    def __init__(self, **kwargs):
        from .geom3D.models.SchNet import SchNet
        super(SchNetWrapper, self).__init__(kwargs)
        self.model = SchNet(**kwargs)

    def _forward_batch_to_model(self, data):
        return self.model(
            data.z,
            data.pos,
            data.batch,
            edge_index=data.edge_index,
            Q=data.charge,
            S=data.spin,
        )

class PaiNNWrapper(ModelWrapper):
    def __init__(self, **kwargs):
        from .geom3D.models.PaiNN import PaiNN
        super(PaiNNWrapper, self).__init__(kwargs)
        self.model = PaiNN(**kwargs)

    def _forward_batch_to_model(self, data):
        return self.model(
            data.z,
            data.pos,
            data.edge_index,
            data.batch,
            Q=data.charge,
            S=data.spin,
        )
        
class SpookyNetWrapper(ModelWrapper):
    def __init__(self, **kwargs):
        from .spookynet.spookynet import SpookyNet
        super(SpookyNetWrapper, self).__init__(kwargs)
        self.model = SpookyNet(**kwargs).to(torch.float32)

    def _forward_batch_to_model(self, data):
        return self.model(
            data.z, # Z
            data.charge, # Q
            data.spin, # S
            data.pos, # R
            data.idx_i, # idx_i
            data.idx_j, # idx_j
            use_forces=False,
            use_dipole=False,
            num_batch=len(data.charge),
            batch_seg=data.batch_seg
        )[0].unsqueeze(-1)
        
class OrbitAllWrapper(ModelWrapper):
    def __init__(self, config, **kwargs):
        super(OrbitAllWrapper, self).__init__(kwargs)
        config.charge_shift = False # TODO: improve this temporary fix
        # if config.multitask:
        #     from .orbitall.models.model import OrbitAllMT
        #     self.model = OrbitAllMT(config)
        # else:
        #     from .orbitall.models.model import OrbitAll
        #     self.model = OrbitAll(config)
        from .orbitall.models.model import OrbitAll
        self.model = OrbitAll(config)

    def _forward_batch_to_model(self, data, task_name=None):
        return self.model(data.lr_vl, task_name=task_name)

class EquiformerV2Wrapper(ModelWrapper):
    def __init__(self, **kwargs):
        from .equiformer_v2.equiformer_v2_qm9 import EquiformerV2_QM9
        super(EquiformerV2Wrapper, self).__init__(kwargs)
        self.model = EquiformerV2_QM9(None, None, None, **kwargs)

    def _forward_batch_to_model(self, data):
        return self.model(
            data,
            Q=data.charge,
            S=data.spin,
        ).unsqueeze(-1)

class NequIPWrapper(ModelWrapper):
    def __init__(self, **kwargs):
        from .geom3D.models.NequIP.model import model_from_config
        super(NequIPWrapper, self).__init__(kwargs)
        self.model = model_from_config(config=kwargs, initialize=True)

    def _forward_batch_to_model(self, data):
        return self.model({
            "edge_index": data.edge_index,
            "pos": data.pos,
            "atom_types": data.z,
            "charge": data.charge,
            "spin": data.spin,
            "batch": data.batch,
        })["total_energy"]
    
class SphereNetWrapper(ModelWrapper):
    def __init__(self, **kwargs):
        from .geom3D.models.SphereNet import SphereNet
        super(SphereNetWrapper, self).__init__(kwargs)
        self.model = SphereNet(**kwargs)

    def _forward_batch_to_model(self, data):
        return self.model(
            data.z,
            data.pos,
            data.batch,
            edge_index=data.edge_index,
            Q=data.charge,
            S=data.spin,
        )