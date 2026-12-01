from dataclasses import dataclass
from typing import Sequence, List

import torch

import torch_gauge.o3
from torch_gauge.o3.spherical import SphericalTensor


@dataclass
class VerletList:
    """
    The padded Verlet-List class for tracking and manipulating relational data.

    Assuming in-edges and out-edges are identical (undirected graph).

    Warning:
        Due to the padding, the current VerletList scheme will break vanilla Batch Normalization
        operation on edges. MaskedBatchNorm2d will be implemented in the future for edge feature
        normalization.
    """

    def __init__(self):
        self.neighbor_idx = None
        self.ndata = {}
        self.edata = {}
        self.edge_mask = None
        self.n_nodes = None
        self.PADSIZE = None
        self.batch_num_nodes = None
        self._dst_edim_locators = None

    def from_mask(
        self,
        verlet_mask: torch.BoolTensor,
        padding_size,
        num_nodes,
        one_body_data,
        two_body_data,
    ):
        device = verlet_mask.device
        self.PADSIZE = padding_size
        self.n_nodes = num_nodes
        self.batch_num_nodes = torch.tensor([self.n_nodes], dtype=torch.long, device=device)

        in_degrees = verlet_mask.long().sum(1)
        assert (
            in_degrees.max().item() <= self.PADSIZE
        ), f"The max node degree must be smaller than the padding size, got {in_degrees.max().item()} and {self.PADSIZE} instead"
        src_raw = (
            torch.arange(num_nodes, dtype=torch.long, device=device)
            .unsqueeze(0)
            .expand(num_nodes, num_nodes)[verlet_mask]
        )

        # Scatter the src node-ids to the (N*PADDING_SIZE) padded table
        src_locators_1d = torch.tensor(
            [
                dstid * self.PADSIZE + src_location
                for dstid in range(self.n_nodes)
                for src_location in range(in_degrees[dstid])
            ],
            dtype=torch.long,
            device=device
        )
        src_edim_locators_flattened = torch.tensor(
            [
                src_location
                for dstid in range(self.n_nodes)
                for src_location in range(in_degrees[dstid])
            ],
            dtype=torch.long,
            device=device
        )
        src_edim_locators = torch.zeros(num_nodes, num_nodes, dtype=torch.long, device=device)
        src_edim_locators[verlet_mask] = src_edim_locators_flattened

        self.neighbor_idx = (
            torch.zeros(self.n_nodes * self.PADSIZE, dtype=torch.long, device=device)
            .scatter_(
                dim=0,
                index=src_locators_1d,
                src=src_raw,
            )
            .view(self.n_nodes, self.PADSIZE)
        )

        self.edge_mask = (
            torch.zeros(self.n_nodes * self.PADSIZE, dtype=torch.bool, device=device)
            .scatter_(
                dim=0,
                index=src_locators_1d,
                src=torch.ones(src_raw.size(0), dtype=torch.bool, device=device),
            )
            .view(self.n_nodes, self.PADSIZE)
        )

        self._dst_edim_locators = (
            torch.zeros(self.n_nodes, self.PADSIZE, dtype=torch.long, device=device)
            .masked_scatter_(
                mask=self.edge_mask,
                source=src_edim_locators.t()[verlet_mask],
            )
            .view(self.n_nodes, self.PADSIZE)
        )

        self.ndata = one_body_data
        # edata can be understood as node data with additional "neighborhood" dimensions
        # To make padding easier, always unsqueeze at least one trailing dimension
        self.edata = {
            k: self._scatter_efeat(edata, verlet_mask, src_raw)
            for k, edata in two_body_data.items()
        }

        return self

    def from_dgl(self, g: "dgl.DGLGraph", padding_size, nkeys, ekeys):
        """
        The interface for generating Verlet-list from the ``dgl.DGLGraph`` class
        in the DGL library https://docs.dgl.ai/api/python/dgl.DGLGraph.html.

        Only scalar type tensors are supported.
        """
        self.PADSIZE = padding_size
        self.n_nodes = g.num_nodes()
        self.batch_num_nodes = torch.LongTensor([self.n_nodes])

        src_raw, dst_raw, eid_raw = g.in_edges(torch.arange(self.n_nodes), form="all")
        in_degrees = g.in_degrees(torch.arange(self.n_nodes))

        # Scatter the src node-ids to the (N*PADDING_SIZE) padded table
        src_locators_1d = torch.LongTensor(
            [
                dstid * self.PADSIZE + src_location
                for dstid in range(self.n_nodes)
                for src_location in range(in_degrees[dstid])
            ]
        )
        src_edim_locators = torch.LongTensor(
            [
                src_location
                for dstid in range(self.n_nodes)
                for src_location in range(in_degrees[dstid])
            ]
        )
        g.edata["dst_edim_locators"] = torch.zeros_like(src_edim_locators)
        g.edata["dst_edim_locators"][g.edge_ids(src_raw, dst_raw)] = src_edim_locators
        self._dst_edim_locators = (
            torch.zeros(self.n_nodes * self.PADSIZE, dtype=src_raw.dtype)
            .scatter_(
                dim=0,
                index=src_locators_1d,
                src=g.edata["dst_edim_locators"][eid_raw],
            )
            .view(self.n_nodes, self.PADSIZE)
        )

        self.neighbor_idx = (
            torch.zeros(self.n_nodes * self.PADSIZE, dtype=src_raw.dtype)
            .scatter_(
                dim=0,
                index=src_locators_1d,
                src=src_raw,
            )
            .view(self.n_nodes, self.PADSIZE)
        )

        self.edge_mask = (
            torch.zeros(self.n_nodes * self.PADSIZE, dtype=torch.bool)
            .scatter_(
                dim=0,
                index=src_locators_1d,
                src=torch.ones(eid_raw.size(0), dtype=torch.bool),
            )
            .view(self.n_nodes, self.PADSIZE)
        )

        self.ndata = {k: g.ndata[k] for k in nkeys}
        self.edata = {
            k: torch.zeros(
                self.n_nodes * self.PADSIZE,
                g.edata[k][0, ...].numel(),
                dtype=g.edata[k].dtype,
            )
            .scatter_(
                dim=0,
                index=src_locators_1d.unsqueeze(1).expand(
                    -1, g.edata[k][0, ...].numel()
                ),
                src=g.edata[k][eid_raw, ...].view(g.edata[k].shape[0], -1),
            )
            .view(self.n_nodes, self.PADSIZE, *g.edata[k].shape[1:])
            for k in ekeys
        }
        return self

    def _scatter_efeat(self, edata, verlet_mask, src_raw):
        device = verlet_mask.device
        if isinstance(edata, torch.Tensor):
            if not verlet_mask.any():
                return torch.zeros(
                    self.n_nodes, self.PADSIZE, *edata.shape[2:], dtype=edata.dtype, device=device
                )
            return (
                torch.zeros(
                    self.n_nodes,
                    self.PADSIZE,
                    *edata.shape[2:],
                    dtype=edata.dtype,
                    device=device
                )
                .view(self.n_nodes, self.PADSIZE, -1)
                .masked_scatter_(
                    mask=self.edge_mask.unsqueeze(-1),
                    source=edata[verlet_mask, ...].view(src_raw.shape[0], -1),
                )
                .view(self.n_nodes, self.PADSIZE, *edata.shape[2:])
            )
        elif isinstance(edata, SphericalTensor):
            if not verlet_mask.any():
                return edata.self_like(
                    torch.zeros(
                        self.n_nodes,
                        self.PADSIZE,
                        *edata.shape[2:],
                        dtype=edata.ten.dtype,
                        device=device
                    )
                )
            out_ten = (
                torch.zeros(
                    self.n_nodes,
                    self.PADSIZE,
                    *edata.shape[2:],
                    dtype=edata.ten.dtype,
                    device=device
                )
                .view(self.n_nodes, self.PADSIZE, -1)
                .masked_scatter_(
                    mask=self.edge_mask.unsqueeze(-1),
                    source=edata.ten[verlet_mask, ...].view(src_raw.shape[0], -1),
                )
                .view(self.n_nodes, self.PADSIZE, *edata.shape[2:])
            )
            return edata.self_like(out_ten)

    def query_src(self, src_feat):
        """
        Returns the src-node data scattered into the neighbor-list frame.

        When applied to an edge-data tensor, this function generates a higher-order
        view (k+1 hop) of the underlying k-hop graph structure.

        Args:
            src_feat (torch.Tensor or SphericalTensor):
                The data to be queried, must be contiguous.
        """
        flattened_neighboridx = self.neighbor_idx.view(-1)
        if isinstance(src_feat, torch.Tensor):
            flattened2d_src = src_feat.view(src_feat.shape[0], -1)
            flattened_out = (
                flattened2d_src[flattened_neighboridx, ...]
                .view(*self.neighbor_idx.shape, flattened2d_src.shape[1])
                .mul_(self.edge_mask.unsqueeze(2))
            )
            return flattened_out.view(*self.neighbor_idx.shape, *src_feat.shape[1:])
        elif isinstance(src_feat, SphericalTensor):
            flattened2d_src = src_feat.ten.view(src_feat.ten.shape[0], -1)
            flattened_out = (
                flattened2d_src[flattened_neighboridx, ...]
                .view(*self.neighbor_idx.shape, flattened2d_src.shape[1])
                .mul_(self.edge_mask.unsqueeze(2))
            )
            return src_feat.__class__(
                flattened_out.view(*self.neighbor_idx.shape, *src_feat.shape[1:]),
                rep_dims=tuple(dim + 1 for dim in src_feat.rep_dims),
                metadata=src_feat.metadata,
                rep_layout=src_feat.rep_layout,
                num_channels=src_feat.num_channels,
            )

    def to_src_first_view(self, data):
        """
        Flipping src / dst node indexing order without inverting the data.

        Note:
            When the underlying data is a dense matrix, this operation reduces to
            a matrix transpose operation.

        Args:
            data (torch.Tensor or SphericalTensor):
                The data to be transposed, must be contiguous.
        """
        scatter_ten = (self.neighbor_idx * self.PADSIZE + self._dst_edim_locators)[
            self.edge_mask
        ]
        if isinstance(data, torch.Tensor):
            out_ten = torch.zeros_like(data).view(self.n_nodes * self.PADSIZE, -1)
            out_ten[scatter_ten, :] = data.view(self.n_nodes, self.PADSIZE, -1)[
                self.edge_mask, :
            ]
            return out_ten.view_as(data)
        elif isinstance(data, SphericalTensor):
            out_ten = torch.zeros_like(data.ten).view(self.n_nodes * self.PADSIZE, -1)
            out_ten[scatter_ten, :] = data.ten.view(self.n_nodes, self.PADSIZE, -1)[
                self.edge_mask, :
            ]
            return data.self_like(out_ten.view_as(data.ten))
        else:
            raise NotImplementedError

    def to(self, device):
        """
        Args:
              device (torch.device): The device to which the data of the VerletList will be transferred.
        """
        self.neighbor_idx = self.neighbor_idx.to(device)
        self.ndata = {
            k: v.to(device) if v is not None else None for k, v in self.ndata.items()
        }
        self.edata = {
            k: v.to(device) if v is not None else None for k, v in self.edata.items()
        }
        self.edge_mask = self.edge_mask.to(device)
        self._dst_edim_locators = self._dst_edim_locators.to(device)
        self.batch_num_nodes = self.batch_num_nodes.to(device)
        return self

    def to_numpy_dict(self):
        return {
            "PADSIZE": self.PADSIZE,
            "n_nodes": self.n_nodes,
            "neighbor_idx": self.neighbor_idx.numpy(),
            "edge_mask": self.edge_mask.numpy(),
            "_dst_edim_locators": self._dst_edim_locators.numpy(),
            "batch_num_nodes": self.batch_num_nodes.numpy(),
            "ndata": {nk: torch_gauge.o3.to_numpy(nv) for nk, nv in self.ndata.items()},
            "edata": {ek: torch_gauge.o3.to_numpy(ev) for ek, ev in self.edata.items()},
        }

    def from_numpy_dict(self, src_dict):
        self.PADSIZE = src_dict["PADSIZE"]
        self.n_nodes = src_dict["n_nodes"]
        self.neighbor_idx = torch.from_numpy(src_dict["neighbor_idx"])
        self.edge_mask = torch.from_numpy(src_dict["edge_mask"])
        self._dst_edim_locators = torch.from_numpy(src_dict["_dst_edim_locators"])
        self.batch_num_nodes = torch.from_numpy(src_dict["batch_num_nodes"])
        self.ndata = {
            nk: torch_gauge.o3.from_numpy(nv) for nk, nv in src_dict["ndata"].items()
        }
        self.edata = {
            ek: torch_gauge.o3.from_numpy(ev) for ek, ev in src_dict["edata"].items()
        }
        return self

    @staticmethod
    def batch(vls: Sequence["VerletList"]):
        """
        Batching a list of VerletLists.

        Returns:
            A VerletList instance containing batched data and indices.

        Warning:
            In the current version, taking batch of batched VerletLists is not supported.
        """
        batched_vl = VerletList()
        batched_vl.PADSIZE = vls[0].PADSIZE
        batched_vl.batch_num_nodes = torch.cat([vl.batch_num_nodes for vl in vls])
        batched_vl.n_nodes = torch.sum(batched_vl.batch_num_nodes)
        bnn_offsets = torch.repeat_interleave(
            torch.cat(
                [torch.LongTensor([0]), torch.cumsum(batched_vl.batch_num_nodes, dim=0)]
            )[:-1],
            batched_vl.batch_num_nodes,
        )
        batched_vl.neighbor_idx = torch.cat(
            [vl.neighbor_idx for vl in vls], dim=0
        ) + bnn_offsets.unsqueeze(1)
        batched_vl.edge_mask = torch.cat([vl.edge_mask for vl in vls], dim=0)
        batched_vl.ndata = {}
        for nk, nfeat in vls[0].ndata.items():
            if isinstance(nfeat, SphericalTensor):
                batched_vl.ndata[nk] = nfeat.self_like(
                    torch.cat([vl.ndata[nk].ten for vl in vls], dim=0)
                )
            elif isinstance(nfeat, torch.Tensor):
                batched_vl.ndata[nk] = torch.cat([vl.ndata[nk] for vl in vls], dim=0)
            else:
                raise NotImplementedError
        batched_vl.edata = {}
        for ek, efeat in vls[0].edata.items():
            if isinstance(efeat, SphericalTensor):
                batched_vl.edata[ek] = efeat.self_like(
                    torch.cat([vl.edata[ek].ten for vl in vls], dim=0)
                )
            elif isinstance(efeat, torch.Tensor):
                batched_vl.edata[ek] = torch.cat([vl.edata[ek] for vl in vls], dim=0)
            elif efeat is None:
                batched_vl.edata[ek] = None
            else:
                raise NotImplementedError

        batched_vl._dst_edim_locators = torch.cat(
            [vl._dst_edim_locators for vl in vls], dim=0
        )

        return batched_vl

    def batch_sharded(
        self,
        verlet_masks: List[torch.BoolTensor],
        padding_size: int,
        batch_num_nodes: torch.LongTensor,
        one_body_data,
        two_body_data,
    ):
        self.PADSIZE = padding_size
        self.batch_num_nodes = batch_num_nodes
        self.n_nodes = batch_num_nodes.sum().item()
        
        neighbor_idx_list = []
        edge_mask_list = []
        dst_edim_locators_list = []
        for verlet_mask in verlet_masks:
            neighbor_idx, edge_mask, dst_edim_locators = self.build_verlet_tables(verlet_mask, padding_size)
            neighbor_idx_list.append(neighbor_idx)
            edge_mask_list.append(edge_mask)
            dst_edim_locators_list.append(dst_edim_locators)
        bnn_offsets = torch.repeat_interleave(
            torch.cat([torch.LongTensor([0]), torch.cumsum(batch_num_nodes, dim=0)])[:-1],
            batch_num_nodes,
        )
        self.neighbor_idx = torch.cat(neighbor_idx_list, dim=0) + bnn_offsets.unsqueeze(1)
        self.edge_mask = torch.cat(edge_mask_list, dim=0)
        self._dst_edim_locators = torch.cat(dst_edim_locators_list, dim=0)
        
        self.ndata = one_body_data
        self.edata = two_body_data
        return self
    
    def build_verlet_tables(self, verlet_mask: torch.BoolTensor, pad: int):
        device = verlet_mask.device
        N = verlet_mask.size(0)
        assert verlet_mask.ndim == 2 and verlet_mask.size(1) == N

        in_degrees = verlet_mask.long().sum(1)  # (N,)
        if int(in_degrees.max().item()) > pad:
            raise ValueError(f"max degree {int(in_degrees.max().item())} > PADSIZE {pad}")

        dst, src = verlet_mask.nonzero(as_tuple=True)  # row-major: dst outer, src inner
        E = dst.numel()
        start = torch.cumsum(in_degrees, 0) - in_degrees               # (N,)
        idx = torch.arange(E, device=device, dtype=torch.long)         # (E,)
        slot = idx - start[dst]                                        # (E,)
        flat = dst * pad + slot
        neighbor_idx_flat = torch.zeros((N * pad,), dtype=torch.long, device=device)
        edge_mask_flat    = torch.zeros((N * pad,), dtype=torch.bool, device=device)

        neighbor_idx_flat[flat] = src
        edge_mask_flat[flat] = True

        neighbor_idx = neighbor_idx_flat.view(N, pad)
        edge_mask = edge_mask_flat.view(N, pad)
        src_edim_locators = torch.zeros((N, N), dtype=torch.long, device=device)
        src_edim_locators[dst, src] = slot
        reverse_slot = src_edim_locators[src, dst]  # (E,) exact equivalent
        dst_edim_flat = torch.zeros((N * pad,), dtype=torch.long, device=device)
        dst_edim_flat[flat] = reverse_slot
        dst_edim_locators = dst_edim_flat.view(N, pad)

        return neighbor_idx, edge_mask, dst_edim_locators
