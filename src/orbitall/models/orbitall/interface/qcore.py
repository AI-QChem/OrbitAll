"""Converting AO indices from qcore to torch-gauge's convention"""

from pathlib import Path

import torch
from torch_gauge.o3 import SphericalTensor
from pymatgen.core import Element

THIS_FOLDER = Path(__file__).parent
RAW_3IDX = THIS_FOLDER / "overlap3idx.pt"
GXTB_3IDX = THIS_FOLDER / "gxtb_overlap3idx.pt"
SYM_DICT = { el.Z: el.symbol for el in Element if el.Z <= 83}
ATNUM_DICT = { el.symbol: el.Z for el in Element if el.Z <= 83}

class NestedBufferDict(torch.nn.Module):
    def __init__(self, d):
        super().__init__()
        self._keys = []

        for k, v in d.items():
            if isinstance(v, torch.Tensor):
                self.register_buffer(k, v)
            elif isinstance(v, dict):
                setattr(self, k, NestedBufferDict(v))
            else:
                raise TypeError(f"Unsupported type at key {k}: {type(v)}")
            self._keys.append(k)

    def __getitem__(self, key):
        return getattr(self, key)

    def items(self):
        for k in self._keys:
            yield k, getattr(self, k)

    def as_dict(self):
        out = {}
        for k in self._keys:
            v = getattr(self, k)
            if isinstance(v, NestedBufferDict):
                out[k] = v.as_dict()
            else:
                out[k] = v
        return out

class OneBodyToSpherical(torch.nn.Module):
    def __init__(self, metadata, rep_dim):
        """
        Converting the one-body features loaded from qcore-orbnet_equi to torch-gauge's SphericalTensor.
        Note:
            Torch-gauge's ordering of magnetic quantum numbers is the reverse of QCore's;
            and Qcore's basis index is in the (n, l, m) incremental order.
        """
        super().__init__()
        self.rep_dim = rep_dim
        self.metadata = torch.LongTensor(metadata)
        offset = 0
        out_ids = []
        for l, n in enumerate(self.metadata):
            in_idx = torch.arange(offset, offset + n * (2 * l + 1), dtype=torch.long)
            out_idx = in_idx.view(-1, 2 * l + 1).t().flip(0).contiguous().view(-1)
            out_ids.append(out_idx)
            offset += n * (2 * l + 1)
        self.out_ids = torch.nn.Parameter(torch.cat(out_ids), requires_grad=False)
        self.num_channels_1d = self.metadata.sum().item()
        self.out_rep_layout = torch.nn.Parameter(
            SphericalTensor.generate_rep_layout_1d_(self.metadata), requires_grad=False
        )

    def forward(self, feat_ten):
        sp_feat_ten = torch.index_select(feat_ten, dim=self.rep_dim, index=self.out_ids)
        return SphericalTensor(
            sp_feat_ten,
            rep_dims=(self.rep_dim,),
            metadata=self.metadata.unsqueeze(0),
            num_channels=(self.num_channels_1d,),
            rep_layout=(self.out_rep_layout.data,),
        )


class TwoBodyToSpherical(torch.nn.Module):
    def __init__(self, metadata, rep_dims, basis_layout, valence_only=True):
        """
        Converting the two-body features loaded from qcore-orbnet_equi to torch-gauge's SphericalTensor.

        The returned 2d-SO(3) tensor is of symmetric layout along the rep_dims.

        Note:
            The source representation layout of two-body tensor depends on the basis set used in the
            electronic structure calculation.
        """
        super().__init__()
        self.metadata = torch.LongTensor(metadata)
        self.rep_dims = rep_dims
        self.angular_map = {
            "s": 0,
            "p": 1,
            "d": 2,
            "f": 3,
            "g": 4,
            "h": 5,
        }
        # Really, really tedious but seems no better way to handle it :<
        out_repid_map = {}
        n_irreps_per_l = torch.arange(len(metadata), dtype=torch.long) * 2 + 1
        rep_offsets = torch.cat(
            [
                torch.LongTensor([0]),
                torch.cumsum(self.metadata * n_irreps_per_l, dim=0)[:-1],
            ]
        )
        self.num_channels_1d = self.metadata.sum().item()
        self.num_reps_1d = int((self.metadata * n_irreps_per_l).sum().item())
        for element, aos_map in basis_layout.items():
            repid_map = torch.zeros(len(aos_map), dtype=torch.long)
            dst_n_current = 0
            l_last = 0
            m_qcore = 0
            for aoid, aoname in enumerate(aos_map):
                n, l = int(aoname[0]), self.angular_map[aoname[1]]
                if l > l_last:
                    if m_qcore != 0:
                        raise ValueError(
                            f"Invalid basis index: element={element}, l={l}, m={m_qcore}"
                        )
                    dst_n_current = 0

                if not valence_only:
                    dst_n_current = n - l
                # Reversing the magnetic quantum numbers to match the ordering
                m_out = 2 * l - m_qcore
                repid_map[aoid] = (
                    rep_offsets[l] + dst_n_current + m_out * self.metadata[l]
                )

                # Update m and n
                if m_qcore == 2 * l:
                    m_qcore = 0
                    if valence_only:
                        dst_n_current += 1
                    if dst_n_current > self.metadata[l]:
                        raise ValueError(
                            f"Number of shells exceeding the metadata: element={element}, l={l}, n={dst_n_current} "
                        )
                else:
                    m_qcore += 1
                l_last = l

            out_repid_map[element] = torch.nn.Parameter(repid_map, requires_grad=False)

        self.out_repid_map = torch.nn.ParameterDict(out_repid_map)
        self.out_rep_layout = torch.nn.Parameter(
            SphericalTensor.generate_rep_layout_1d_(self.metadata), requires_grad=False
        )

    def forward(self, atomsybs, feat_ten: torch.Tensor):
        dst_rep_ids1d = torch.cat([self.out_repid_map[ele] for ele in atomsybs])
        dst_offsets1d = torch.arange(
            len(atomsybs), dtype=torch.long, device=feat_ten.device
        ).repeat_interleave(
            torch.tensor(
                [len(self.out_repid_map[ele]) for ele in atomsybs],
                dtype=torch.long,
                device=feat_ten.device,
            )
        )
        dst_flat_ids1d = dst_offsets1d * self.num_reps_1d + dst_rep_ids1d
        sp_2body_feat_ten_flat = torch.zeros(
            *feat_ten.shape[: self.rep_dims[0]],
            (self.num_reps_1d * len(atomsybs)) ** 2,
            *feat_ten.shape[self.rep_dims[1] + 1 :],
            dtype=feat_ten.dtype,
            device=feat_ten.device,
        )
        # Scatter interleaved representations to the padded 2d layout
        dst_flat_ids2d = (
            dst_flat_ids1d.unsqueeze(1) * (self.num_reps_1d * len(atomsybs))
            + dst_flat_ids1d.unsqueeze(0)
        ).view(-1)
        sp_2body_feat_ten_flat.index_add_(
            self.rep_dims[0], dst_flat_ids2d, feat_ten.flatten(*self.rep_dims)
        )
        sp_2body_feat_ten = (
            sp_2body_feat_ten_flat.view(
                *feat_ten.shape[: self.rep_dims[0]],
                len(atomsybs),
                self.num_reps_1d,
                len(atomsybs),
                self.num_reps_1d,
                *feat_ten.shape[self.rep_dims[1] + 1 :],
            )
            .transpose(self.rep_dims[1], self.rep_dims[1] + 1)
            .contiguous()
        )
        return SphericalTensor(
            sp_2body_feat_ten,
            rep_dims=tuple(d + 2 for d in self.rep_dims),
            metadata=self.metadata.unsqueeze(0).repeat(2, 1),
            num_channels=(self.num_channels_1d, self.num_channels_1d),
            rep_layout=(self.out_rep_layout.data, self.out_rep_layout.data),
        )


class OneBodySphericalToInterleaved(torch.nn.Module):
    def __init__(self, metadata, basis_name, padding_size=128):
        """
        Converting the orbnet_equi-predicted spherical tensor to qcore's interleaved layout.

        Note:
            The output representation layout depends on the basis set used in the
            electronic structure calculation.
        """
        super().__init__()
        self.metadata = torch.LongTensor(metadata)
        self.padding_size = padding_size
        out_repid_map = torch.zeros(120, self.padding_size, dtype=torch.long)
        out_repid_mask = torch.zeros(120, self.padding_size, dtype=torch.uint8)
        if basis_name == "def2-tzvp-jkfit":
            basis_metadata = {
                # In the order of (ns, np, nd, nf, ng, nh)
                # Experimental so manually parsed...
                1: (2, 2, 2, 0, 0, 0),
                6: (10, 8, 5, 1, 1, 0),
                7: (10, 8, 4, 2, 1, 0),
                8: (10, 8, 4, 2, 1, 0),
                9: (10, 8, 4, 2, 1, 0),
                15: (13, 11, 9, 4, 1, 0),
                16: (13, 11, 9, 4, 1, 0),
                17: (13, 11, 9, 4, 1, 0),
            }
        else:
            raise NotImplementedError
        # Intended to use with a DFT ao/df basis, principal indices starting from 0
        n_irreps_per_l = torch.arange(len(metadata), dtype=torch.long) * 2 + 1
        rep_offsets = torch.cat(
            [
                torch.LongTensor([0]),
                torch.cumsum(self.metadata * n_irreps_per_l, dim=0)[:-1],
            ]
        )
        self.num_channels_1d = self.metadata.sum().item()
        self.num_reps_1d = int((self.metadata * n_irreps_per_l).sum().item())
        for element, shell_counts in basis_metadata.items():
            src_id = 0
            for l, N_l in enumerate(shell_counts):
                for dst_n_current in range(N_l):
                    if dst_n_current > self.metadata[l]:
                        raise ValueError(
                            f"Number of shells exceeding the metadata: element={element}, l={l}, n={dst_n_current} "
                        )
                    for m_qcore in range(2 * l + 1):
                        # Reversing the magnetic quantum numbers to match the ordering
                        m_out = 2 * l - m_qcore
                        out_repid_map[element, src_id] = (
                            rep_offsets[l] + dst_n_current + m_out * self.metadata[l]
                        )
                        out_repid_mask[element, src_id] = 1
                        src_id += 1

        self.register_buffer("out_repid_map", out_repid_map)
        self.register_buffer("out_repid_mask", out_repid_mask.bool())

    def forward(self, atomic_numbers, src_ten: torch.Tensor):
        # This module is "unsafe", the user need to make sure the input metadata
        # matches the model. Using padding-masking strategy to allow batched operations
        assert src_ten.dim() == 2
        dst_rep_ids = self.out_repid_map[atomic_numbers, :]
        dst_rep_mask = self.out_repid_mask[atomic_numbers, :]
        # Number of basis fns must match
        # Gather the padded 1d layout to the interleaved representations
        out_ten_padded = torch.gather(src_ten, dim=1, index=dst_rep_ids)
        out_ten = out_ten_padded[dst_rep_mask]
        return out_ten

    def reverse_atomic(self, atomic_numbers, out_ten: torch.Tensor):
        # Not really the backward function
        assert out_ten.dim() == 1
        dst_rep_ids = self.out_repid_map[atomic_numbers, :]
        dst_rep_mask = self.out_repid_mask[atomic_numbers, :]
        # Scatter the interleaved representations to the padded 1d layout
        out_ten_padded = torch.zeros(
            dst_rep_ids.shape, device=out_ten.device, dtype=out_ten.dtype
        )
        out_ten_padded[dst_rep_mask] = out_ten
        src_ten = torch.zeros(
            atomic_numbers.shape[0],
            self.num_reps_1d,
            device=out_ten.device,
            dtype=out_ten.dtype,
        )
        src_ten = src_ten.scatter_add_(dim=1, index=dst_rep_ids, src=out_ten_padded)
        return src_ten


class OneBodyReduction(torch.nn.Module):
    def __init__(self, metadata, basis_layout, valence_only=True):
        super().__init__()
        self.metadata = torch.LongTensor(metadata)
        self.angular_map = {
            "s": 0,
            "p": 1,
            "d": 2,
            "f": 3,
            "g": 4,
            "h": 5,
        }
        self.atomic_number_map = ATNUM_DICT
        n_irreps_per_l = torch.arange(len(metadata), dtype=torch.long) * 2 + 1
        rep_offsets = torch.cat(
            [
                torch.LongTensor([0]),
                torch.cumsum(self.metadata * n_irreps_per_l, dim=0)[:-1],
            ]
        )
        self.num_channels_1d = self.metadata.sum().item()
        self.num_reps_1d = int((self.metadata * n_irreps_per_l).sum().item())
        raw_3idx = torch.load(str(RAW_3IDX.absolute()))

        self.n_out = raw_3idx["H"].shape[0]
        reduction_coefficients = torch.zeros(84, self.num_reps_1d**2, self.n_out)
        self.possible_atomic_numbers = [
            self.atomic_number_map[el]
            for el in basis_layout.keys()
            if el in self.atomic_number_map.keys()
        ]
        for element, aos_map in basis_layout.items():
            if not element in self.atomic_number_map:
                continue
            src_3idx = raw_3idx[element]
            repid_map = torch.zeros(len(aos_map), dtype=torch.long)
            dst_n_current = 0
            l_last = 0
            m_qcore = 0
            for aoid, aoname in enumerate(aos_map):
                n, l = int(aoname[0]), self.angular_map[aoname[1]]
                if l > l_last:
                    if m_qcore != 0:
                        raise ValueError(
                            f"Invalid basis index: element={element}, l={l}, m={m_qcore}"
                        )
                    dst_n_current = 0

                if not valence_only:
                    dst_n_current = n - l
                # Reversing the magnetic quantum numbers to match the ordering
                m_out = 2 * l - m_qcore
                repid_map[aoid] = (
                    rep_offsets[l] + dst_n_current + m_out * self.metadata[l]
                )

                # Update m and n
                if m_qcore == 2 * l:
                    m_qcore = 0
                    if valence_only:
                        dst_n_current += 1
                    if dst_n_current > self.metadata[l]:
                        raise ValueError(
                            f"Number of shells exceeding the metadata: element={element}, l={l}, n={dst_n_current} "
                        )
                else:
                    m_qcore += 1
                l_last = l
            padded_3idx_flat = torch.zeros(
                self.n_out,
                self.num_reps_1d**2,
                dtype=src_3idx.dtype,
            )
            # Scatter interleaved idx coefficients to the padded 2d layout
            dst_flat_ids2d = (
                repid_map.unsqueeze(1) * self.num_reps_1d + repid_map.unsqueeze(0)
            ).view(-1)
            padded_3idx_flat.index_add_(1, dst_flat_ids2d, src_3idx.flatten(1, 2))
            reduction_coefficients[
                self.atomic_number_map[element]
            ] = padded_3idx_flat.transpose(0, 1)

        self.register_buffer(
            "reduction_coefficients", reduction_coefficients, persistent=False
        )

    def forward(self, atomic_numbers, feat_ten: torch.Tensor):
        # feat_ten: (nat, nreps1d, nreps1d, nfeat)
        assert feat_ten.dim() == 4
        assert feat_ten.shape[1:3] == (
            self.num_reps_1d,
            self.num_reps_1d,
        )
        out = torch.zeros(
            feat_ten.shape[0],
            feat_ten.shape[3],
            self.n_out,
            device=feat_ten.device,
            dtype=feat_ten.dtype,
        )
        for ele in self.possible_atomic_numbers:
            elemask = atomic_numbers == ele
            if elemask.sum() == 0:
                continue
            out[elemask] = (
                feat_ten[elemask]
                .flatten(1, 2)
                .transpose(1, 2)
                .matmul(self.reduction_coefficients[ele])
            )
        return out.transpose(1, 2)

class GxTBOneBodyReduction(torch.nn.Module):
    def __init__(self, metadata, basis_layout):
        super().__init__()
        if isinstance(metadata, list):
            metadata = torch.LongTensor(metadata)
        self.metadata = metadata
        self.basis_layout = basis_layout
        self.angular_map = {
            "s": 0,
            "p": 1,
            "d": 2,
            "f": 3,
            "g": 4,
            "h": 5,
        }
        self.SYM_DICT = { el.Z: el.symbol for el in Element }
        self.gxtb_overlap = NestedBufferDict(torch.load(str(GXTB_3IDX.absolute())))
        
        self._setup()
    
    def _setup(self, lmax=5):
        self.n_each_l = torch.zeros(lmax + 1, dtype=torch.long)
        self.n_each_l[:len(self.metadata)] = self.metadata.clone()
        self.n_ms_each_l = torch.tensor([(2*l+1)*n for l, n in enumerate(self.n_each_l)], dtype=torch.long)
        self.num_reps_1d = torch.sum(self.n_ms_each_l).item()
    
    def forward(self, syms, feat_ten: torch.Tensor, contr_coeffs):
        # feat_ten: (nat, nreps1d, nreps1d, nfeat)
        assert feat_ten.dim() == 4
        assert feat_ten.shape[1:3] == (
            self.num_reps_1d,
            self.num_reps_1d,
        )
        F = feat_ten.flatten(1, 2).transpose(1, 2)
        Q = self._get_qtensors(contr_coeffs, syms).float()
        out = torch.bmm(F, Q).transpose(1, 2)
        return out # (nat, nfeat, nout)
    
    def _get_qtensors(self, contr_coeffs, syms):
        qtensors = []
        n_ms_total = torch.sum(self.n_ms_each_l).item()
        for sym, cs in zip(syms, contr_coeffs):
            cs = cs / cs.norm()
            reduction_coeffs = self.gxtb_overlap[sym]["coeffs"]
            cids = self.gxtb_overlap[sym]["prim_idx"]
            reweighted = reduction_coeffs * (cs[None, :, None] * cs[None, None, :])
            n_out, n_prim, _ = reweighted.shape
            tmp = torch.zeros((n_out, n_ms_total, n_prim), device=reweighted.device, dtype=reweighted.dtype)
            tmp.index_add_(1, cids, reweighted)
            out = torch.zeros((n_out, n_ms_total, n_ms_total), device=reweighted.device, dtype=reweighted.dtype)
            out.index_add_(2, cids, tmp)
            qtensor_flattened = out.permute(1, 2, 0).flatten(0, 1)
            qtensors.append(qtensor_flattened)
        return torch.stack(qtensors, dim=0)