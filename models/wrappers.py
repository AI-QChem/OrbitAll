import torch
import torch.nn as nn

from torch_scatter import scatter

from .shifts import ElementShift, ChargeShift, Normalizer

class ModelWrapper(nn.Module):
    def __init__(self, kwargs={}):
        super(ModelWrapper, self).__init__()
        kwargs.pop("name", None)  # Remove model name from the model config
        self.elementwise_shift = None
        self.charge_shift = None
        self.normalizer = None
        
    def forward(self, batch):
        pred = self._forward_batch_to_model(batch)
        if self.normalizer is not None:
            pred = self.normalizer.inverse_transform(pred)
        if self.charge_shift is not None:
            shift = self.charge_shift(batch.charge)
            pred = shift + pred
        if self.elementwise_shift is not None:
            shift = self.elementwise_shift(batch.z)
            shift = scatter(shift, batch.batch, dim=0, reduce=self.elementwise_shift_reduction)
            pred = shift + pred
        return pred
    
    def _forward_batch_to_model(self, batch):
        raise NotImplementedError("Subclass must implement forward method")
    
    def load_elementwise_shift(self, elements, shifts, reduction="sum"):
        self.elementwise_shift = ElementShift(elements, shifts)
        self.elementwise_shift_reduction = reduction
        
    def load_charge_shift(self, charges, shifts):
        self.charge_shift = ChargeShift(charges, shifts)
        
    def load_normalizer(self, mean, std):
        self.normalizer = Normalizer(mean, std)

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
        
class OrbSpinWrapper(ModelWrapper):
    def __init__(self, config):
        super(OrbSpinWrapper, self).__init__()
        if config.multitask:
            from .orbspin.models.model import OrbSpinMT
            self.model = OrbSpinMT(config)
        else:
            from .orbspin.models.model import OrbSpin
            self.model = OrbSpin(config)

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