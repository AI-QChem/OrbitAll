"""
Building blocks of the O(3)^2 equivariant OrbNetEqui
"""

import math

import torch
import torch.nn as nn
from torch_gauge.nn import IELin, KernelBroadcast, RepNorm1d
from torch_gauge.o3 import O3Tensor
from torch_gauge.o3.clebsch_gordan import CGPCoupler
from torch_gauge.o3.functional import NormContraction1d
from torch_gauge.o3.rsh import RSHxyz
from torch_gauge.verlet_list import VerletList

from qcm_ml.orbnet_equi.config import AOConfig
from qcm_ml.orbnet_equi.models.rbf import GTO
from qcm_ml.orbnet_equi.interface.qcore import (
    OneBodyReduction,
    OneBodyToSpherical,
    TwoBodyToSpherical,
)
from qcm_ml.orbnet_equi.util.functional import NormLayer, resolve_activation

EDGE_PADDING_SIZE = 32


class GraphLoader(nn.Module):
    """
    Equivariant and differentiable graph generation for AO features
    Currently only supports unbatched feature matrices
    """

    def __init__(self, config: AOConfig, load_onebody=True):
        """
        Args:
            config : AOConfig2
        """
        super().__init__()
        
        # configs
        self.density_kernel = config.orbital_features
        self.spin_polarized = config.openshell
        self.kernel_spins = config.kernel_spins
        self.use_fermi_level = config.use_fermi_level
        self.effective_temperatures = config.effective_temperatures
        
        self.load_onebody = load_onebody
        self.nfeats = config.one_body_features
        self.efeats = config.two_body_features
        self.shells_map = config.shells_map
        # torch-gauge interface
        self.onebody2sp = OneBodyToSpherical(config.metadata_in_1body_so3, rep_dim=1)
        self.twobody2sp = TwoBodyToSpherical(
            config.metadata_2body_so3, rep_dims=(0, 1), basis_layout=self.shells_map
        )
        if not load_onebody:
            self.onebody_reduction = OneBodyReduction(
                config.metadata_2body_so3, basis_layout=self.shells_map
            )
        self._edge_dim = len(config.two_body_features)
        self.register_buffer(
            "_ecut",
            torch.tensor(
                [config.edge_cutoffs[feat] for feat in config.two_body_features]
            ),
        )

    @staticmethod
    def approx_zero(edges):
        moll = torch.sum(torch.abs(edges.data["atom_moll"]), dim=1)
        return torch.isclose(moll, torch.zeros_like(moll), atol=1e-7)

    @staticmethod
    def zero_edges_id(edges):
        moll = torch.sum(torch.abs(edges.data["moll_factor"]), dim=1)
        return moll == 0

    def forward(
        self,
        mol_feature,
        low_memory=True,
        padding_size=EDGE_PADDING_SIZE,
    ):
        # nao = number of atomic orbitals
        # nfeat = number of 2body features, i.e. if T = {F, P, S, H}, then 4.
        # nreps1d = number of 1D representations of the 2-body features, e.g. [2,1,0,0,0], then 2*1 + 1*3 = 5
        # nout = reduction coefficients out channel. Here, 60.
        X = mol_feature.feat_2body.type(self._ecut.dtype)  # (nao, nao, nfeat)

        two_body_data, one_body_data = {}, {}
        num_nodes = len(mol_feature.molecule.atomic_numbers)  # number of atoms

        if self.density_kernel:
            freq = torch.tensor(self.effective_temperatures)
            if not self.spin_polarized:
                if len(mol_feature.occs) != len(mol_feature.eorbs):
                    occs = torch.zeros_like(mol_feature.eorbs)
                    occs[: len(mol_feature.occs)] = mol_feature.occs
                else:
                    occs = mol_feature.occs
                occ_kernel = torch.exp(
                    (mol_feature.homo - mol_feature.eorbs)
                    .unsqueeze(1)
                    .mul(freq.unsqueeze(0))
                    .abs()
                    .neg()
                ).mul(occs.unsqueeze(1))
                vir_kernel = torch.exp(
                    (mol_feature.lumo - mol_feature.eorbs)
                    .unsqueeze(1)
                    .mul(freq.unsqueeze(0))
                    .abs()
                    .neg()
                ).mul((2 - occs).unsqueeze(1))
                mo_kernel = torch.cat([occ_kernel, vir_kernel], dim=1).t()
                kernel_densities = (
                    mol_feature.orbitals.t()
                    .unsqueeze(0)
                    .mul(mo_kernel.unsqueeze(1))
                    .matmul(mol_feature.orbitals)
                    .permute(1, 2, 0)
                    .type(self._ecut.dtype)
                )
                X = torch.cat([X, kernel_densities], dim=-1)
            else:
                for spin in self.kernel_spins:
                    occs = mol_feature.occs[spin, ...]
                    if self.use_fermi_level:
                        e_ref_occ = mol_feature.fermi[spin]
                        e_ref_vir = mol_feature.fermi[spin]
                    else:
                        e_ref_occ = mol_feature.homo[spin]
                        e_ref_vir = mol_feature.lumo[spin]
                    eorbs = mol_feature.eorbs[spin, ...]
                    occ_kernel = torch.exp(
                        (eorbs - e_ref_occ)
                        .unsqueeze(1)
                        .mul(freq.unsqueeze(0))
                    ).mul(occs.unsqueeze(1))
                    vir_kernel = torch.exp(
                        (e_ref_vir - eorbs)
                        .unsqueeze(1)
                        .mul(freq.unsqueeze(0))
                    ).mul((1 - occs).unsqueeze(1))
                    mo_kernel = torch.cat([occ_kernel, vir_kernel], dim=1).t()
                    orbitals = mol_feature.orbitals[spin, ...]
                    kernel_densities = (
                        orbitals.t()
                        .unsqueeze(0)
                        .mul(mo_kernel.unsqueeze(1))
                        .matmul(orbitals)
                        .permute(1, 2, 0)
                        .type(self._ecut.dtype)
                    )
                    X = torch.cat([X, kernel_densities], dim=-1)
        # nreps1d = number of 1D representations of the 2-body features, e.g. [2,1,0,0,0], then 2*1 + 1*3 = 5
        folded_X = self.twobody2sp(
            mol_feature.molecule.symbols, X
        )  # (nat, nat, nreps1d, nreps1d, nfeat)
        if self.load_onebody:
            H_a = torch.stack(
                [mol_feature.feat_1body[feat] for feat in self.efeats],
                dim=-1,
            ).type(self._ecut.dtype)
        else:
            # diagonal element fetching
            diagonal_X = folded_X.ten[
                torch.eye(num_nodes, dtype=torch.bool)
            ]  # (nat, nreps1d, nreps1d, nfeat)
            H_a = self.onebody_reduction(
                mol_feature.molecule.atomic_numbers, diagonal_X
            )  # (nat, nout, nfeat)

        # diagonal elements saved in ["atom_f"]
        one_body_data["atom_f"] = O3Tensor.from_so3(
            self.onebody2sp(H_a).unfold(update_self=True), parity=1
        )  # (nat, nout*nfeat)

        # Apply pairwise L=0 AO feature transformations
        folded_X = O3Tensor.from_so3(
            folded_X, parity=1
        )  # (nat, nat, nreps1d, nreps1d, nfeat)
        ao_norm_trans = -torch.log(
            folded_X.ten.pow(2).sum((2, 3)).sqrt() + 1e-6
        )  # (nat, nat, nfeat)

        # Geometry in Bohr
        coord_xyz: torch.Tensor = mol_feature.geometry.type(self._ecut.dtype)
        one_body_data["coordinates_xyz"] = coord_xyz
        xyzdiff = coord_xyz.unsqueeze(0) - coord_xyz.unsqueeze(1)
        two_body_data["distances"] = torch.norm(
            xyzdiff, dim=2, keepdim=True
        )  # (nat, nat, 1)

        feat_mask = ao_norm_trans < 12
        verlet_mask = feat_mask.any(-1)
        # Discard diagonal blocks
        verlet_mask = torch.logical_and(
            ~torch.eye(num_nodes, dtype=torch.bool), verlet_mask
        )  # (nat, nat)
        if low_memory:
            ao_in_mask_ten = torch.logical_and(
                ~(folded_X.ten == 0).any(-1),
                verlet_mask.unsqueeze(2).unsqueeze(3),
            ).bool()
            two_body_data["ao_in_mask"] = folded_X.self_like(ao_in_mask_ten)
            one_body_data["ao_in_content"] = folded_X.ten[ao_in_mask_ten, :]
            two_body_data["ao_in"] = None
        else:
            two_body_data["ao_in"] = folded_X

        two_body_data["unit_vec"] = torch.zeros_like(xyzdiff)
        # Discard the on-site nans to compute RSHs
        two_body_data["unit_vec"][verlet_mask, :] = (
            xyzdiff[verlet_mask, :] / two_body_data["distances"][verlet_mask, :]
        )
        one_body_data["atomic_numbers"] = torch.LongTensor(
            mol_feature.molecule.atomic_numbers
        )
        one_body_data["charge"] = mol_feature.charge.clone().detach().float()
        mol_feature.lr_vl = VerletList().from_mask(
            verlet_mask, padding_size, num_nodes, one_body_data, two_body_data
        )

        if low_memory:
            del mol_feature.feat_2body
            mol_feature.feat_2body = None
            del one_body_data, two_body_data, X, folded_X

        return mol_feature


class MiniDenseLoader(nn.Module):
    """
    Only fills in the metadata to the VerletList, without cutoffs
    """

    def __init__(self):
        super().__init__()

    def forward(self, mol_feature, **kwargs):
        two_body_data, one_body_data = {}, {}
        num_nodes = len(mol_feature.molecule.atomic_numbers)

        # Discard diagonal blocks
        verlet_mask = ~torch.eye(num_nodes, dtype=torch.bool)
        mol_feature.lr_vl = VerletList().from_mask(
            verlet_mask, num_nodes, num_nodes, one_body_data, two_body_data
        )

        return mol_feature


class BatchTransform(nn.Module):
    """
    Currently only supports molecules of the same size and without cutoffs
    """

    def __init__(self, config: AOConfig):
        """
        Args:
            config : AOConfig2
        """
        super().__init__()
        self.nfeats = config.one_body_features
        self.efeats = config.two_body_features
        self.shells_map = config.shells_map
        # torch-gauge interface
        self.onebody2sp = OneBodyToSpherical(config.metadata_in_1body_so3, rep_dim=1)
        self.twobody2sp = TwoBodyToSpherical(
            config.metadata_2body_so3, rep_dims=(1, 2), basis_layout=self.shells_map
        )
        self.onebody_reduction = OneBodyReduction(
            config.metadata_2body_so3, basis_layout=self.shells_map
        )
        self._edge_dim = len(config.two_body_features)
        self.register_buffer(
            "_ecut",
            torch.tensor(
                [config.edge_cutoffs[feat] for feat in config.two_body_features]
            ),
        )

    def forward(self, mol_feature):
        num_nodes = len(mol_feature.molecule[0].atomic_numbers)
        X = mol_feature.feat_2body.type(self._ecut.dtype)
        folded_X = self.twobody2sp(mol_feature.molecule[0].symbols, X)
        H_a = self.onebody_reduction(
            mol_feature.atomic_numbers.flatten().long(),
            torch.diagonal(folded_X.ten, dim1=1, dim2=2)
            .permute(0, 4, 1, 2, 3)
            .flatten(0, 1),
        )
        mol_feature.lr_vl.ndata["atom_f"] = O3Tensor.from_so3(
            self.onebody2sp(H_a).unfold(update_self=True), parity=1
        )

        folded_X = O3Tensor.from_so3(folded_X, parity=1)

        diag_mask = ~torch.eye(num_nodes, dtype=torch.bool, device=X.device)
        # Geometry in Bohr
        coord_xyz: torch.Tensor = mol_feature.geometry.type(self._ecut.dtype)
        mol_feature.lr_vl.ndata["coordinates_xyz"] = coord_xyz.flatten(0, 1)
        xyzdiff = coord_xyz.unsqueeze(1) - coord_xyz.unsqueeze(2)
        distances = torch.zeros(
            *xyzdiff.shape[:3], 1, dtype=xyzdiff.dtype, device=xyzdiff.device
        )
        distances[:, diag_mask] = torch.norm(xyzdiff[:, diag_mask], dim=2, keepdim=True)
        mol_feature.lr_vl.edata["distances"] = distances.flatten(0, 1)

        # Discard diagonal blocks
        mol_feature.lr_vl.edata["ao_in"] = O3Tensor(
            folded_X.ten.flatten(0, 1),
            (2, 3),
            metadata=folded_X.metadata,
            num_channels=folded_X.num_channels,
            rep_layout=folded_X.rep_layout,
        )

        univecs = torch.zeros_like(xyzdiff)
        # Discard the on-site nans to compute RSHs
        univecs[:, diag_mask, :] = xyzdiff[:, diag_mask, :] / distances[:, diag_mask, :]
        mol_feature.lr_vl.edata["unit_vec"] = univecs.flatten(0, 1)
        mol_feature.lr_vl.ndata[
            "atomic_numbers"
        ] = mol_feature.atomic_numbers.flatten().long()
        mol_feature.lr_vl.ndata["charge"] = mol_feature.charge

        return mol_feature


class EmbeddingSO3(nn.Module):
    """
    Embedding layer for SO(3) node and edge features.

    Using radial basis functions of the invariant content to apply gate on
    raw features, followed by MLPs to transform the embeddings.

    Warning:
         Edge batchnorm is currently broken. Need to implement MaskedBatchNorm2d in the future.
    """

    def __init__(
        self,
        node_metadata_in,
        node_metadata_out,
        edge_metadata_in,
        edge_dim=4,
        edge_bf_dim=8,
        attn_dim=32,
        block_dim=8,
        norm="batch",
        activation="swish",
    ):
        """
        Args:
            node_metadata_in : the SO(3) representation metadata for input 1-body features
            node_metadata_out: the output SO(3) metadata for 1-body features
            edge_dim : the number of unique operators for input 2-body features
            edge_bf_dim: the number of expansion channels for a 2-body feature element
            attn_dim: the dimension of attention head (edge) output
            norm: normalization layer type
            activation: activation function type
        """
        super().__init__()

        self._node_metadata_in = node_metadata_in
        # [16, 0, 8, 0, 4, 0, 0, 0, 0] * ndim
        self._node_metadata_out = node_metadata_out
        # [128, 24, 48, 8, 24, 4, 12, 2, 6, 0]
        self._edge_dim = edge_dim
        self._ebf_dim = edge_bf_dim
        self._attn_dim = attn_dim
        self._block_dim = block_dim
        self._norm = norm
        self._activation = activation

        self._dim = node_metadata_out.sum().item()

        # ACTIVATIONS
        self.activation = resolve_activation(self._activation)
        self.norm1 = RepNorm1d(
            self._dim,
            self._norm,
            n_invariant_channels=self._node_metadata_out[0].item(),
            mode="inv",
        )
        self.norm2 = NormLayer(self._attn_dim, "none")

        # RBF. Radial Basis Functions.
        self.kernel_rbf = GTO(self._edge_dim, self._ebf_dim, eps=0.3, alpha=1.08)
        self.rbf_layer = nn.Linear(
            edge_metadata_in.sum().pow(2).item() * self._edge_dim * self._ebf_dim,
            self._attn_dim,
            bias=False,
        )

        # NODE
        self.node_linear_layer1 = IELin(
            self._node_metadata_in, self._node_metadata_out, group="o3"
        )
        self.node_linear_layer2 = nn.Linear(self._dim, self._dim, bias=True)
        self.node_linear_layer3 = IELin(
            self._node_metadata_out, self._node_metadata_out, group="o3"
        )

        # EDGE
        self.edge_linear_layer1 = nn.Linear(self._edge_dim, self._block_dim, bias=False)

        # RSH. Real Solid Harmonics.
        max_l = len(node_metadata_out) // 2 - 1
        self.rshmodule = RSHxyz(max_l=max_l)

    def forward(self, vl):
        if vl.edata["ao_in"] is None:
            ao_in_ten = torch.zeros(
                *vl.edata["ao_in_mask"].shape,
                self._edge_dim,
                dtype=vl.ndata["ao_in_content"].dtype,
                device=vl.ndata["ao_in_content"].device,
            ).masked_scatter_(
                vl.edata["ao_in_mask"].ten.unsqueeze(-1),
                vl.ndata["ao_in_content"],
            )
            vl.edata["ao_in"] = vl.edata["ao_in_mask"].self_like(ao_in_ten)

        # RBF
        ao_in = vl.edata["ao_in"].invariant()
        ao_f = -torch.log(ao_in + 1e-6)
        kernel_rbfs = self.kernel_rbf(ao_f).mul_(
            vl.edge_mask.unsqueeze(2).unsqueeze(3).unsqueeze(4).unsqueeze(5)
        )
        vl.edata["rbf"] = self.rbf_layer(
            (kernel_rbfs + kernel_rbfs.transpose(2, 3)).flatten(2, 5)
        )

        # NODE
        h0 = self.node_linear_layer1(vl.ndata["atom_f"])
        h1, g1 = self.norm1(h0)
        h1_a = self.activation(self.node_linear_layer2(h1))
        vl.ndata["node_0"] = self.node_linear_layer3(h0 + g1.scalar_mul(h1_a))

        # EDGE
        vl.edata["edge"] = vl.edata["ao_in"].self_like(
            self.edge_linear_layer1(vl.edata["ao_in"].ten)
        )

        # RSH
        vl.edata["rshs"] = self.rshmodule(vl.edata["unit_vec"])

        return vl.ndata["node_0"], vl.edata["edge"]


class BraKetInteraction(nn.Module):
    """O(3)^2 equivariant interaction module"""

    def __init__(
        self,
        node_metadata,
        edge_metadata,
        attn_dim=32,
        heads_num=8,
        block_dim=8,
        norm="node",
        activation="swish",
        cg_precision=torch.float32,
    ):
        """
        Args:
            node_metadata: O(3) metadata of node features
            edge_metadata: O(3) metadata of edge features
            heads_num: the number of attention heads
            norm: normalization layer type
            activation: name of the activation function employed
        """
        super().__init__()
        self._node_metadata = node_metadata
        # [128, 24, 48, 8, 24,
        # 4, 12, 2, 6, 0]
        self._edge_metadata = edge_metadata
        # [2, 0, 1, 0, 0, 0, 0, 0, 0, 0]
        self._attn_dim = attn_dim
        self._norm = norm
        self._ndim = node_metadata.sum().item()
        self._edim = edge_metadata.sum().item()
        self._activation = activation
        self._heads_num = heads_num
        self._block_dim = block_dim
        self.scale = 1.0 / math.sqrt(self._attn_dim)

        # MSG
        self.msg_layer1 = nn.Linear(heads_num, heads_num, bias=True)
        self.msg_layer2 = nn.Linear(heads_num, heads_num, bias=True)

        # STATE
        self.geostategen = KernelBroadcast(edge_metadata[::2] * self._block_dim)
        self.state_layer0 = nn.Linear(
            self._ndim, edge_metadata[::2].sum().item() * self._block_dim, bias=True
        )
        self.state_layer1 = IELin(
            node_metadata, edge_metadata * self._block_dim, group="o3"
        )

        # GEO
        self._geo_dim = node_metadata[::2].sum().item()
        self.geo_layer = nn.Linear(
            self._edim * self._block_dim * heads_num * 2, self._geo_dim, bias=False
        )
        self.geoconv = KernelBroadcast(node_metadata[::2])

        self.onsite_cg1 = CGPCoupler(
            node_metadata,
            edge_metadata * self._block_dim * self._heads_num * 2,
            trunc_in=False,
            dtype=cg_precision,
        )
        self._geom_metadata = torch.zeros_like(node_metadata).long()
        self._geom_metadata[::2] = node_metadata[::2]
        self.register_buffer(
            "_state_replayout",
            O3Tensor.generate_rep_layout_1d_(
                self._edge_metadata * self._block_dim * self._heads_num * 2
            ),
        )
        self._state_nchannels = (
            torch.sum(self._edge_metadata).item()
            * self._block_dim
            * self._heads_num
            * 2
        )
        self.register_buffer(
            "_message_invariant_idx",
            O3Tensor.generate_rep_layout_1d_(self._edge_metadata * self._block_dim * 2)[
                2
            ],
        )

        self.node_pre1 = IELin(
            edge_metadata * block_dim * heads_num * 2, node_metadata, group="o3"
        )
        self.register_buffer(
            "polar_mask",
            (O3Tensor.generate_rep_layout_1d_(self._node_metadata)[3] == 1),
        )
        self.node_pre3 = IELin(self.onsite_cg1.metadata_out, node_metadata, group="o3")

        self.norm = RepNorm1d(
            self._ndim,
            self._norm,
            n_invariant_channels=self._node_metadata[0].item(),
            mode="inv",
        )
        self.node_post1 = nn.Linear(self._ndim, self._ndim, bias=True)
        self.node_post2 = nn.Linear(self._ndim, self._ndim, bias=True)

        self.activation = resolve_activation(self._activation)

    def forward(self, vl: VerletList, level=1):
        node = vl.ndata[f"node_{level - 1}"]
        attn_bra_ten = node.ten.view(node.shape[0], 1, -1)
        attn_ket_ten = vl.query_src(node.ten)
        attn_prim = (
            torch.zeros(
                *attn_ket_ten.shape[:2],
                node.num_channels[0],
                device=node.ten.device,
                dtype=node.ten.dtype,
            )
            .index_add(
                2,
                node.rep_layout[0][2, :],
                attn_bra_ten * attn_ket_ten,
            )
            .mul_(self.scale)
        )
        a = torch.sum(
            attn_prim.view(node.shape[0], -1, self._attn_dim, self._heads_num)
            * vl.edata["rbf"].unsqueeze(-1),
            dim=2,
        )
        a = self.activation(self.msg_layer1(a))
        a = self.activation(self.msg_layer2(a)) * vl.edge_mask.unsqueeze(2)
        
        # finishes eqn 17 - 21

        # State-operator message passing (low l)
        rshs_in = vl.edata["rshs"]
        invar_bra_ten = node.invariant().view(node.shape[0], 1, -1)
        projected_geom_ten = self.geostategen(
            rshs_in, self.state_layer0(invar_bra_ten)
        ).view(*rshs_in.shape[:2], -1, self._block_dim)
        projected_node_ten = self.state_layer1(node).ten.view(
            node.shape[0], 1, -1, self._block_dim
        )
        projected_state_ten = projected_geom_ten + projected_node_ten
        ops_state_ket_ten = torch.sum(
            projected_state_ten.unsqueeze(3) * vl.edata["edge"].ten, dim=2
        )
        ops_state_bra_ten = vl.to_src_first_view(ops_state_ket_ten)
        message_state_ten = torch.stack(
            (ops_state_bra_ten, ops_state_ket_ten), dim=4
        ).flatten(2, 4)

        accu_message_state = O3Tensor(
            message_state_ten.unsqueeze(3).mul(a.unsqueeze(2)).sum(1).flatten(1, 2),
            (1,),
            self._edge_metadata.unsqueeze(0) * self._block_dim * self._heads_num * 2,
            rep_layout=(self._state_replayout.data,),
            num_channels=(self._state_nchannels,),
        )

        # Geometric message passing (high l)
        m = NormContraction1d.apply(
            message_state_ten,
            self._message_invariant_idx,
            (*message_state_ten.shape[:2], self._block_dim * self._edim * 2),
            2,
            1e-4,
        )
        am = (a.unsqueeze(2) * m.unsqueeze(3)).flatten(2, 3)
        accu_message_geom = self.geoconv(rshs_in, self.geo_layer(am)).sum(1)

        # On-site tensor coupling
        in_state = self.node_pre1(accu_message_state)
        in_state.ten[..., self.polar_mask] = (
            accu_message_geom + in_state.ten[..., self.polar_mask]
        )
        cgp_state = self.onsite_cg1(node, accu_message_state)
        cgp_state = self.node_pre3(cgp_state)

        new_invariant, new_gauge = self.norm(in_state + cgp_state)
        new_invariant = self.activation(
            self.node_post2(self.activation(self.node_post1(new_invariant)))
        )
        # Residual connection
        vl.ndata[f"node_{level}"] = node + new_gauge.scalar_mul(new_invariant)

        return vl.ndata[f"node_{level}"], vl.edata["edge"]


class SelfInteraction1d(nn.Module):
    """Point-wise interaction for node features"""

    def __init__(
        self,
        metadata,
        norm="batch",
        activation="swish",
        cg_precision=torch.float32,
    ):
        """
        Args:
            metadata: O(3) metadata of input features
            norm: normalization layer type
            activation: name of the activation function employed
        """
        super().__init__()
        self._norm = norm
        self._activation = activation
        self._dim = metadata.sum().item()

        self.norm1 = RepNorm1d(
            self._dim, self._norm, n_invariant_channels=metadata[0].item(), mode="inv"
        )
        self.preg = IELin(metadata, metadata, group="o3")
        self.pre1 = nn.Linear(self._dim, self._dim, bias=True)
        self.pre2 = nn.Linear(self._dim, self._dim, bias=True)

        self.onsite_cg = CGPCoupler(
            metadata, metadata, trunc_in=True, dtype=cg_precision
        )
        self.postg = IELin(self.onsite_cg.metadata_out, metadata, group="o3")

        self.norm2 = RepNorm1d(
            self._dim,
            self._norm,
            n_invariant_channels=metadata[0].item(),
            mode="inv",
        )
        self.post1 = nn.Linear(self._dim, self._dim, bias=True)
        self.post2 = nn.Linear(self._dim, self._dim, bias=True)

        self.activation = resolve_activation(self._activation)

    def forward(self, feat):
        f0 = feat

        # NN Transformation 1
        h0, g0 = self.norm1(self.preg(f0))
        h1 = self.activation(self.pre2(self.activation(self.pre1(h0))))
        f1 = g0.scalar_mul(h1)

        cgp_out = self.postg(self.onsite_cg(f0, f1))

        # NN Transformation 2
        h2, g2 = self.norm2(cgp_out)
        h3 = self.activation(self.post2(self.activation(self.post1(h2))))
        f2 = g2.scalar_mul(h3)
        f3 = feat + f1 + f2

        return f3


class ElementDec(nn.Module):
    """Element-specific decoding layers for basis-dependent targets"""

    def __init__(self, possible_atomic_numbers, metadata_in, metadata_out):
        super().__init__()
        self.possible_atomic_numbers = possible_atomic_numbers
        self.metadata_in = metadata_in
        self.metadata_out = metadata_out
        self.weights = torch.nn.ModuleDict(
            {
                str(an): IELin(metadata_in, metadata_out, group="o3")
                for an in possible_atomic_numbers
            }
        )
        self.isotropic_shifts = torch.nn.Embedding.from_pretrained(
            torch.zeros(120, metadata_out[0], dtype=torch.float64), freeze=False
        )
        self.num_channels_out = metadata_out.sum().item()
        self.register_buffer(
            "out_rep_layout", O3Tensor.generate_rep_layout_1d_(metadata_out)
        )
        self.num_reps_out = self.out_rep_layout.shape[1]

    def forward(self, atomic_numbers, feat: O3Tensor):
        out_ten = torch.zeros(
            *feat.shape[:-1],
            self.num_reps_out,
            device=feat.ten.device,
            dtype=feat.ten.dtype,
        )
        for an in self.possible_atomic_numbers:
            mask = atomic_numbers == an
            ele_in = feat.self_like(feat.ten[mask, ...])
            if ele_in.ten.numel() == 0:
                continue
            ele_out = self.weights[str(an)](ele_in)
            out_ten[mask] = ele_out.ten

        out_bias = self.isotropic_shifts(atomic_numbers)
        out_ten = out_ten.double()
        out_ten[..., : self.metadata_out[0]] = (
            out_ten[..., : self.metadata_out[0]] + out_bias
        )
        return O3Tensor(
            out_ten,
            metadata=self.metadata_out.unsqueeze(0),
            rep_dims=feat.rep_dims,
            rep_layout=(self.out_rep_layout.data,),
            num_channels=(self.num_channels_out,),
        )
