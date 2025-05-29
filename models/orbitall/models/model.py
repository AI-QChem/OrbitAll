import torch
import torch.nn as nn
from torch_gauge.nn import IELin

import numpy as np
from sklearn.linear_model import LinearRegression

from ..config import AOConfig
from .o3 import (
    BraKetInteraction,
    ElementDec,
    EmbeddingSO3,
    SelfInteraction1d,
)
from ..interface.qcore import OneBodySphericalToInterleaved


class ReduceNodes(nn.Module):
    def __init__(self, op="sum"):
        super().__init__()
        self.kwargs = {}
        if op == "sum":
            self.op_name = "sum"
            self.kwargs["keepdim"] = True
        elif op == "none":
            self.op_name = "none"
        else:
            raise NotImplementedError

    def forward(self, vl, feat):
        if self.op_name == "none":
            return feat
        # extract segments
        gbn = vl.batch_num_nodes
        bids = torch.arange(gbn.shape[0], device=feat.device)
        segids = torch.repeat_interleave(bids, gbn)
        assert segids.shape[0] == feat.shape[0]
        # Tensorized summation
        out = torch.zeros(
            gbn.shape[0], *feat.shape[1:], dtype=feat.dtype, device=feat.device
        ).index_add_(0, segids, feat)
        return out


class LinearEffectiveCore:
    """
    Currently simply trains from sklearn linear regression model.
    """

    def __init__(self):
        self.model = LinearRegression(fit_intercept=False)

    def fit(self, x, y):
        self.model.fit(x, y)
        return self.model

    def predict(self, x):
        return self.model.predict(x)

    def score(self, x, y):
        return self.model.score(x, y)

    def get_coef(self, in_tensor=True):
        if in_tensor:
            return torch.tensor(self.model.coef_, dtype=torch.float32)
        else:
            return self.model.coef_

    @staticmethod
    def prep_linear_xy(dataset, p_els, charge_shift=False, task_name=None):
        """p_els = possible elements"""
        
        n_mols = len(dataset)
        mol_n_els = []
        labels = []
        
        for i in range(n_mols):
            mol_feat = dataset[i]
            atomic_numbers = mol_feat.molecule.atomic_numbers
            label = mol_feat.get_label(task_name=task_name).item()
            labels.append(label)
            n_els = []
            for el in p_els:
                n_el = np.sum(atomic_numbers == el)
                n_els.append(n_el)
            if charge_shift:
                charge = mol_feat.molecule.charge
                n_els.append(charge)
            mol_n_els.append(n_els)
            
        return np.array(mol_n_els), np.array(labels)

class ElementShift(nn.Module):
    """Performs element-wise shift to the outputs"""

    def __init__(
        self,
        pre_idx=list(range(1, 119)),
        pre_val=torch.zeros(118),
    ):
        super().__init__()
        pretrained = torch.zeros(120, dtype=torch.float64)
        pretrained[pre_idx] = pre_val.double()
        self.shifts = nn.Embedding.from_pretrained(
            pretrained.unsqueeze(1), freeze=False
        )

    def forward(self, elenums):
        out_shifts = self.shifts(elenums)
        return out_shifts

    def load(
        self,
        pre_idx,
        pre_val,
        dim=None,
    ):
        if dim is None:
            pretrained = torch.zeros(120, dtype=torch.float64)
            pretrained[pre_idx] = pre_val
            self.shifts = nn.Embedding.from_pretrained(
                pretrained.unsqueeze(1), freeze=False
            )
        else:
            pretrained = torch.zeros(120, dim, dtype=torch.float64)
            pretrained[pre_idx] = pre_val
            self.shifts = nn.Embedding.from_pretrained(pretrained, freeze=False)

class ChargeShift(nn.Module):
    def __init__(self, charge_shift=0.):
        super().__init__()
        self.shifts = nn.Linear(1, 1, bias=True)
        self.shifts.weight.data.fill_(charge_shift)
    def forward(self, charge):
        return self.shifts(charge)


class OrbitAll(nn.Module):
    def __init__(self, config: AOConfig):
        super().__init__()
        self._metadata_in_1body_so3 = torch.LongTensor(config.metadata_in_1body_so3)
        # [16, 8, 4, 0, 0]
        self._metadata_2body_so3 = torch.LongTensor(config.metadata_2body_so3)
        # [2, 1, 0, 0, 0]
        self._metadata_1body_o3 = torch.LongTensor(config.metadata_1body_o3)
        # [128, 24, 48, 8, 24, 4, 12, 2, 6, 0]
        self._metadata_out_1body_o3 = torch.LongTensor(config.metadata_out_1body_o3)
        # [13, 0, 11, 0, 9, 0, 4, 0, 1, 0]
        if config.orbital_features:
            orbfeat_dim = len(config.effective_temperatures) * 2 * len(config.kernel_spins)
            self.edim = config.edim + orbfeat_dim
            self.ndim = config.ndim + orbfeat_dim
        else:
            self.edim = config.edim
            self.ndim = config.ndim
        self.attn_heads = config.attn_heads
        self._dim = self._metadata_1body_o3.sum().item()
        self.attn_dim = self._dim // self.attn_heads
        self.block_dim = config.block_dim
        self.erbf_dim = config.erbf_dim
        self.n_conv = config.n_conv
        self.enc_norm = config.enc_norm
        self.graph_norm = config.graph_norm
        self.dec_norm = config.dec_norm
        self.n_decoding = config.n_decoding
        self.activation = config.activation
        self.reduce_op = config.reduce_op
        self.decoding_mode = config.decoding_mode
        self.cg_precision = config.cg_precision
        self.to_qcore = config.to_interleaved
        self.charge_shift = config.charge_shift
        
        metadata_in_1body_o3 = torch.stack(
            [
                self._metadata_in_1body_so3,
                torch.zeros_like(self._metadata_in_1body_so3),
            ],
            dim=1,
        ).view(-1)

        metadata_2body_o3 = torch.stack(
            [self._metadata_2body_so3, torch.zeros_like(self._metadata_2body_so3)],
            dim=1,
        ).view(-1)

        self.embedding_lr = EmbeddingSO3(
            metadata_in_1body_o3 * self.ndim,  # node_metadata_in
            self._metadata_1body_o3,  # node_metadata_out
            self._metadata_2body_so3,  # edge_metadata_in
            edge_dim=self.edim,
            edge_bf_dim=self.erbf_dim,
            attn_dim=self.attn_dim,
            block_dim=self.block_dim,
            norm=self.enc_norm,
            activation=self.activation,
        )

        self.interaction_layers = nn.ModuleList(
            [
                BraKetInteraction(
                    self._metadata_1body_o3,
                    metadata_2body_o3,
                    attn_dim=self.attn_dim,
                    heads_num=self.attn_heads,
                    block_dim=self.block_dim,
                    norm=self.graph_norm,
                    activation=self.activation,
                    cg_precision=self.cg_precision,
                )
                for _ in range(self.n_conv)
            ]
        )

        self.decodings = nn.ModuleList(
            [
                SelfInteraction1d(
                    self._metadata_1body_o3,
                    norm=self.dec_norm,
                    activation=self.activation,
                    cg_precision=self.cg_precision,
                )
                for _ in range(self.n_decoding)
            ]
        )

        if self.decoding_mode == "universal":
            self.out_layer = IELin(self._metadata_1body_o3, self._metadata_out_1body_o3)
            self.reduce_nodes = ReduceNodes(op=self.reduce_op)
        elif self.decoding_mode == "elementwise":
            self.out_layer = ElementDec(
                config.possible_elements,
                self._metadata_1body_o3,
                self._metadata_out_1body_o3,
            )
            self.reduce_nodes = ReduceNodes(op=self.reduce_op)
        elif self.decoding_mode == "scalar":
            self.out_layer = nn.Linear(
                self._metadata_1body_o3.sum().item(), config.output_dim, bias=True
            )
            if self.reduce_op == "homolumogap":
                self.reduce_nodes = ReduceNodes(op="sum")
            else:
                self.reduce_nodes = ReduceNodes(op=self.reduce_op)
        elif self.decoding_mode == "scalarattentive":
            self.out_layer = nn.Linear(
                self._metadata_1body_o3.sum().item(), config.output_dim, bias=True
            )
            self.attn_layer = nn.Linear(
                self._metadata_1body_o3.sum().item(), config.output_dim, bias=False
            )
            self.reduce_nodes = ReduceNodes(op="sum")
        elif self.decoding_mode in [
            "vector",
            "vectornorm",
            "vectorsqr",
            "polarization",
        ]:
            out_metadata_o3 = torch.zeros_like(self._metadata_1body_o3)
            out_metadata_o3[0] = 1
            out_metadata_o3[2] = 1
            self.out_layer = IELin(self._metadata_1body_o3, out_metadata_o3)
            self.reduce_nodes = ReduceNodes(op="sum")
        elif self.decoding_mode == "spatial":
            out_metadata_o3 = torch.zeros_like(self._metadata_1body_o3)
            out_metadata_o3[0] = 2
            out_metadata_o3[2] = 1
            self.out_layer = IELin(self._metadata_1body_o3, out_metadata_o3)
            # self.out_layer.weight.data.zero_()
            # self.out_layer.bias.data.zero_()
            self.reduce_nodes = ReduceNodes(op="sum")
        elif self.decoding_mode == "density":
            self.density_layer = ElementDec(
                config.possible_elements,
                self._metadata_1body_o3,
                self._metadata_out_1body_o3,
            )
            self.out_qcore = OneBodySphericalToInterleaved(
                self._metadata_out_1body_o3[::2], "def2-tzvp-jkfit"
            )
        else:
            raise NotImplementedError(
                f"Unsupported decoding mode: {self.decoding_mode}"
            )

        if self.decoding_mode in [
            "scalar",
            "spatial",
            "polarization",
            "scalarattentive",
        ]:
            self.shifts = ElementShift()
            if self.charge_shift:
                self.charge_shifts = ChargeShift()

    def forward(self, vl, **kwargs):
        self.embedding_lr(vl)

        # Message passing on padded neighbor-lists
        for idx in range(self.n_conv):
            self.interaction_layers[idx](vl, idx + 1)

        atom_out = vl.ndata[f"node_{self.n_conv}"]
        atom_out.ten[..., (atom_out.rep_layout[0][3] == -1)] = 0

        # Atom-wise decoding
        for idy in range(self.n_decoding):
            atom_out = self.decodings[idy](atom_out)

        if self.decoding_mode == "universal":
            atom_res = self.out_layer(atom_out)
            res = atom_res.self_like(self.reduce_nodes(vl, atom_res.ten))
        elif self.decoding_mode == "elementwise":
            atom_res = self.out_layer(vl.ndata["atomic_numbers"], atom_out)
            res = atom_res.self_like(self.reduce_nodes(vl, atom_res.ten))
            if self.to_qcore:
                res = self.out_qcore(vl.ndata["atomic_numbers"], res.ten)
        elif self.decoding_mode == "scalar":
            atom_res = self.out_layer(atom_out.invariant())
            res = self.reduce_nodes(vl, atom_res).double() + self.reduce_nodes(
                vl, self.shifts(vl.ndata["atomic_numbers"])
            )
            if self.charge_shift:
                res += self.charge_shifts(vl.ndata["charge"])
            if self.reduce_op == "homolumogap":
                res = torch.cat([res, (res[:, 1] - res[:, 0]).unsqueeze(1)], dim=1)
        elif self.decoding_mode == "scalarattentive":
            atscal = atom_out.invariant()
            atom_res = self.out_layer(atscal).double() + self.shifts(
                vl.ndata["atomic_numbers"]
            )
            z = self.attn_layer(atscal).double() / 16
            # stable softmax
            # a0 = torch.exp(z - z.max())
            a0 = torch.exp(z)
            res = self.reduce_nodes(vl, atom_res * a0).div(self.reduce_nodes(vl, a0))
            if self.reduce_op == "homolumogap":
                res = torch.cat([res, (res[:, 1] - res[:, 0]).unsqueeze(1)], dim=1)
        elif self.decoding_mode in ["vector", "vectornorm", "vectorsqr"]:
            atom_res = self.out_layer(atom_out)
            charge_like = atom_res.ten[:, 0]
            vector_like = atom_res.ten[:, (3, 1, 2)]  # yzx to xyz
            mean_excess_charge = self.reduce_nodes(vl, charge_like).div(
                vl.batch_num_nodes
            )
            reduced_vec = (
                self.reduce_nodes(
                    vl, charge_like.unsqueeze(1) * vl.ndata["coordinates_xyz"]
                )
                .sub(
                    self.reduce_nodes(vl, vl.ndata["coordinates_xyz"])
                    * mean_excess_charge.unsqueeze(1)
                )
                .add(self.reduce_nodes(vl, vector_like))
            )
            if self.decoding_mode == "vector":
                res = reduced_vec.double()
            elif self.decoding_mode == "vectornorm":
                res = reduced_vec.pow(2).sum(1, keepdim=True).sqrt().double()
            elif self.decoding_mode == "vectorsqr":
                res = reduced_vec.pow(2).sum(1, keepdim=True).double()
            else:
                raise NotImplementedError
        elif self.decoding_mode == "polarization":
            atom_res = self.out_layer(atom_out)
            charge_like = atom_res.ten[:, 0] + self.shifts(
                vl.ndata["atomic_numbers"]
            ).float().squeeze(1)
            vector_like = atom_res.ten[:, (3, 1, 2)]  # yzx to xyz
            excess_vector = self.reduce_nodes(vl, vector_like)
            compensated = (
                self.reduce_nodes(vl, vl.ndata["coordinates_xyz"])
                .mul(excess_vector)
                .sum(1)
                .div(vl.batch_num_nodes)
            )
            res = (
                self.reduce_nodes(vl, charge_like)
                .add(
                    self.reduce_nodes(
                        vl, vector_like.mul(vl.ndata["coordinates_xyz"]).sum(1)
                    )
                )
                .sub(compensated)
                .unsqueeze(1)
            ).double()
        elif self.decoding_mode == "spatial":
            atom_res = self.out_layer(atom_out)
            charge_like = (
                atom_res.ten[:, 0].unsqueeze(1)
                + self.shifts(vl.ndata["atomic_numbers"]).float()
            )
            diffuse_like = atom_res.ten[:, 1].unsqueeze(1)
            displacement = atom_res.ten[:, (4, 2, 3)]
            geometry_center = self.reduce_nodes(
                vl, charge_like * vl.ndata["coordinates_xyz"] + displacement
            ).div(self.reduce_nodes(vl, charge_like))
            gbn = vl.batch_num_nodes
            bids = torch.arange(gbn.shape[0], device=geometry_center.device)
            segids = torch.repeat_interleave(bids, gbn)
            geocenter_broadcasted = torch.index_select(geometry_center, 0, segids)
            delta_xyz = vl.ndata["coordinates_xyz"] - geocenter_broadcasted
            res = self.reduce_nodes(
                vl, (charge_like * delta_xyz.pow(2).sum(1, keepdim=True) + diffuse_like)
            )
            res = res.double()
        elif self.decoding_mode == "density":
            atom_res = self.density_layer(vl.ndata["atomic_numbers"], atom_out)
            res = self.out_qcore(vl.ndata["atomic_numbers"], atom_res.ten).double()
        else:
            raise NotImplementedError

        return res

# class OrbitAllMT(nn.Module):
#     """
#     OrbitAll with multiple tasks
#     """
    
#     def __init__(self, config: AOConfig):
#         super().__init__()
#         self._metadata_in_1body_so3 = torch.LongTensor(config.metadata_in_1body_so3)
#         # [16, 8, 4, 0, 0]
#         self._metadata_2body_so3 = torch.LongTensor(config.metadata_2body_so3)
#         # [2, 1, 0, 0, 0]
#         self._metadata_1body_o3 = torch.LongTensor(config.metadata_1body_o3)
#         # [128, 24, 48, 8, 24, 4, 12, 2, 6, 0]
#         self._metadata_out_1body_o3 = torch.LongTensor(config.metadata_out_1body_o3)
#         # [13, 0, 11, 0, 9, 0, 4, 0, 1, 0]
#         if config.orbital_features:
#             orbfeat_dim = len(config.effective_temperatures) * 2 * len(config.kernel_spins)
#             self.edim = config.edim + orbfeat_dim
#             self.ndim = config.ndim + orbfeat_dim
#         else:
#             self.edim = config.edim
#             self.ndim = config.ndim
#         self.attn_heads = config.attn_heads
#         self._dim = self._metadata_1body_o3.sum().item()
#         self.attn_dim = self._dim // self.attn_heads
#         self.block_dim = config.block_dim
#         self.erbf_dim = config.erbf_dim
#         self.n_conv = config.n_conv
#         self.enc_norm = config.enc_norm
#         self.graph_norm = config.graph_norm
#         self.dec_norm = config.dec_norm
#         self.n_decoding = config.n_decoding
#         self.activation = config.activation
#         self.reduce_op = config.reduce_op
#         self.decoding_mode = config.decoding_mode
#         self.cg_precision = config.cg_precision
#         self.to_qcore = config.to_interleaved
#         self.charge_shift = config.charge_shift
#         self.tasks = config.tasks
        
#         metadata_in_1body_o3 = torch.stack(
#             [
#                 self._metadata_in_1body_so3,
#                 torch.zeros_like(self._metadata_in_1body_so3),
#             ],
#             dim=1,
#         ).view(-1)

#         metadata_2body_o3 = torch.stack(
#             [self._metadata_2body_so3, torch.zeros_like(self._metadata_2body_so3)],
#             dim=1,
#         ).view(-1)

#         self.embedding_lr = EmbeddingSO3(
#             metadata_in_1body_o3 * self.ndim,  # node_metadata_in
#             self._metadata_1body_o3,  # node_metadata_out
#             self._metadata_2body_so3,  # edge_metadata_in
#             edge_dim=self.edim,
#             edge_bf_dim=self.erbf_dim,
#             attn_dim=self.attn_dim,
#             block_dim=self.block_dim,
#             norm=self.enc_norm,
#             activation=self.activation,
#         )

#         self.interaction_layers = nn.ModuleList(
#             [
#                 BraKetInteraction(
#                     self._metadata_1body_o3,
#                     metadata_2body_o3,
#                     attn_dim=self.attn_dim,
#                     heads_num=self.attn_heads,
#                     block_dim=self.block_dim,
#                     norm=self.graph_norm,
#                     activation=self.activation,
#                     cg_precision=self.cg_precision,
#                 )
#                 for _ in range(self.n_conv)
#             ]
#         )
        
#         self.decodings = nn.ModuleDict([
#             [task["task_name"], nn.ModuleList([
#                 SelfInteraction1d(
#                     self._metadata_1body_o3,
#                     norm=self.dec_norm,
#                     activation=self.activation,
#                     cg_precision=self.cg_precision,
#                 )
#                 for _ in range(self.n_decoding)
#             ])] for task in self.tasks
#         ])
        
#         self.poolings = nn.ModuleDict([
#             [
#                 task["task_name"],
#                 self.get_pooling_layer(config, task)
#             ] for task in self.tasks
#         ])

#     def get_pooling_layer(self, config, task):
#         if task["decoding_mode"] == "scalar":
#             return ScalarPooling(config, task)
#         elif task["decoding_mode"] == "scalarattentive":
#             return ScalarAttentivePooling(config, task)
#         else:
#             raise NotImplementedError(
#                 f"Unsupported decoding mode: {task['decoding_mode']}"
#             )

#     def forward(self, vl, task_name=None, **kwargs):
#         if task_name is None:
#             raise ValueError("task_name is required")
        
#         self.embedding_lr(vl)

#         # Message passing on padded neighbor-lists
#         for idx in range(self.n_conv):
#             self.interaction_layers[idx](vl, idx + 1)

#         atom_out = vl.ndata[f"node_{self.n_conv}"]
#         atom_out.ten[..., (atom_out.rep_layout[0][3] == -1)] = 0

#         # Atom-wise decoding
#         for idy in range(self.n_decoding):
#             atom_out = self.decodings[task_name][idy](atom_out)
            
#         res = self.poolings[task_name](atom_out, vl)

#         return res
    
# class ScalarPooling(nn.Module):
#     def __init__(self, config, task):
#         super().__init__()
#         self._metadata_1body_o3 = torch.LongTensor(config.metadata_1body_o3)
        
#         self.out_layer = nn.Linear(
#             self._metadata_1body_o3.sum().item(), task["out_dim"], bias=True
#         )
#         self.reduce_op = task["reduce_op"]
#         self.reduce_nodes = ReduceNodes(op=self.reduce_op)
#         self.shifts = ElementShift()
#         self.charge_shifts = None
#         if task["charge_shift"]:
#             self.charge_shifts = ChargeShift()
        

#     def forward(self, atom_out, vl):
#         atom_res = self.out_layer(atom_out.invariant())
#         res = self.reduce_nodes(vl, atom_res).double() + self.reduce_nodes(
#             vl, self.shifts(vl.ndata["atomic_numbers"])
#         )
#         if self.charge_shifts is not None:
#             res += self.charge_shifts(vl.ndata["charge"])
#         if self.reduce_op == "homolumogap":
#             res = torch.cat([res, (res[:, 1] - res[:, 0]).unsqueeze(1)], dim=1)
#         return res
    
# class ScalarAttentivePooling(nn.Module):
#     def __init__(self, config, task):
#         super().__init__()
#         self._metadata_1body_o3 = torch.LongTensor(config.metadata_1body_o3)
        
#         self.out_layer = nn.Linear(
#             self._metadata_1body_o3.sum().item(), task["out_dim"], bias=True
#         )
#         self.attn_layer = nn.Linear(
#             self._metadata_1body_o3.sum().item(), task["out_dim"], bias=False
#         )
#         self.reduce_op = task["reduce_op"]
#         self.reduce_nodes = ReduceNodes(op="sum")
#         self.shifts = ElementShift()
#         # if task.charge_shift:
#         #     self.charge_shifts = ChargeShift()

#     def forward(self, atom_out, vl):
#         atscal = atom_out.invariant()
#         atom_res = self.out_layer(atscal).double() + self.shifts(
#             vl.ndata["atomic_numbers"]
#         )
#         z = self.attn_layer(atscal).double() / 16
#         a0 = torch.exp(z)
#         res = self.reduce_nodes(vl, atom_res * a0).div(self.reduce_nodes(vl, a0))
#         if self.reduce_op == "homolumogap":
#             res = torch.cat([res, (res[:, 1] - res[:, 0]).unsqueeze(1)], dim=1)
#         return res
