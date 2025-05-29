from typing import Any
import torch
import torch.nn as nn

from .models.model import OrbitAll#, OrbitAllMT
from .models.o3 import BatchTransform, GraphLoader
from .util.data import MolFeature, Molecule

class MolModel(nn.Module):
    """Model warper"""

    def __init__(self, config):
        super().__init__()
        self._config = config
        # if config.multitask:
        #     self.orbitall = OrbitAllMT(self._config)
        # else:
        #     self.orbitall = OrbitAll(self._config)
        self.orbitall = OrbitAll(self._config)

    def forward(self, mol_feat, task_name=None, **kwargs):
        return self.orbitall(mol_feat.lr_vl, task_name=task_name)


# class ForceMolModel(nn.Module):
#     """Model warper"""

#     def __init__(self, config):
#         # TODO: add multitask
#         super().__init__()
#         self._config = config
#         self.orbnet_equi = OrbNetEqui(self._config)
#         self.transform = BatchTransform(self._config)

#     def forward(self, mol_feat, **kwargs):
#         self.transform(mol_feat)
#         lr_vl = mol_feat.lr_vl
#         pred = self.orbnet_equi(lr_vl)
#         forces = self.nuclear_gradients(mol_feat, pred).neg()
#         return pred, forces

#     def nuclear_gradients(self, mol_feat, energy):
#         geom_grad, feat_grads = torch.autograd.grad(
#             energy.sum(),
#             [mol_feat.geometry, mol_feat.feat_2body],
#             retain_graph=True,
#             create_graph=True,
#         )
#         feat_nuclear_grads = mol_feat.feat_grads.flatten(1, 2)
#         feat_nuc_grads = torch.bmm(
#             feat_nuclear_grads.flatten(2, 4), feat_grads.flatten(1, 3).unsqueeze(-1)
#         )
#         model_nuc_grads = feat_nuc_grads.squeeze(-1).view_as(geom_grad) + geom_grad
#         return model_nuc_grads.double()
