import os
import numpy as np
import random
from collections import OrderedDict


import torch
from torch.utils.data import IterableDataset
import torch.distributed as dist
from torch.utils.data import get_worker_info

from torch_gauge.verlet_list import VerletList
from torch_gauge.o3.spherical import O3Tensor
from .data import MolFeature, MolDataset

from timeit import default_timer as timer

from .utilities import get_unit_conversion

def open_shard_mmap(shard_dir):
    def L(name): 
        return np.load(os.path.join(shard_dir, name), mmap_mode="r", allow_pickle=False)

    shard_name = os.path.basename(shard_dir)
    
    ao_len  = L("ao_in_content_lengths.npy")   # shape [N]
    n_atoms = L("n_atoms.npy")                 # shape [N]

    atom_ptr = np.empty(len(n_atoms) + 1, dtype=np.int64)
    atom_ptr[0] = 0
    np.cumsum(n_atoms, out=atom_ptr[1:])

    ao_ptr = np.empty(len(ao_len) + 1, dtype=np.int64)
    ao_ptr[0] = 0
    np.cumsum(ao_len, out=ao_ptr[1:])

    return {
        "pos": L("pos.npy"),
        "z": L("z.npy"),
        "charge": L("charge.npy")[:, None],
        "spin": L("spin.npy")[:, None],
        "label": L("label.npy")[:, None],
        "base_label": L("base_label.npy")[:, None],
        "forces": L("forces.npy"),
        "ao_in_content": L("ao_in_content.npy"),
        "ao_in_mask": L("ao_in_mask.npy"),
        "atom_f": L("atom_f.npy"),
        "verlet_mask": L("verlet_mask.npy"),
        "unit_vec": L("unit_vec.npy"),
        "atom_ptr": atom_ptr,
        "ao_ptr": ao_ptr,
        "n_atoms": n_atoms,
        "n_mols": int(len(n_atoms)),
        "shard_name": shard_name,
    }

def ddp_rank_world():
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank(), dist.get_world_size()
    return 0, 1

class OrbitAllShardStream(IterableDataset):
    """
    Shard streaming dataset for OrbitAll.
    Assumes each shard contains the same number of molecules.
    """
    def __init__(
        self,
        job_config,
        mode="train",
        name=None,
        metadata_1body_so3=None,
        metadata_2body_so3=None,
        shuffle_shards=True,
        shuffle_within=True,
        seed=42,
        cache_shards=2,
        drop_last=True # true for training, false for validation
    ):
        super().__init__()
        self.job_config = job_config
        self.mode = mode
        assert mode in ["train", "val", "test"], "Invalid mode"
        self.name = name
        self.shard_root = job_config.data[f"{mode}_shard_root"]
        self.local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        self.local_world = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
        self.rank = int(os.environ.get("RANK", "0"))
        self.world = int(os.environ.get("WORLD_SIZE", "1"))
        print(os.listdir(self.shard_root))
        self.all_shard_dirs = sorted(
            os.path.join(self.shard_root, d)
            for d in os.listdir(self.shard_root)
            if os.path.isdir(os.path.join(self.shard_root, d))
        )[self.local_rank::self.local_world]
        print(self.all_shard_dirs)
        print(f"Rank {self.rank} of {self.world} has {len(self.all_shard_dirs)} shard dirs")
        for shard_dir in self.all_shard_dirs:
            print(f"Shard dir: {shard_dir}")
        self.shuffle_shards = shuffle_shards
        self.shuffle_within = shuffle_within
        self.binned_batch = job_config.data.get("binned_batch", False)
        self.drop_last = drop_last
        self.seed = int(seed)
        self.epoch = 0
        self.cache_shards = cache_shards
        assert job_config.data["batch_size"] % self.world == 0, "Batch size must be divisible by world size"
        self.mb_size = job_config.data["batch_size"] // self.world
        print(f"Rank {self.rank} of {self.world} has {self.mb_size} batch size")

        # very small cache of open memmaps (dict: shard_dir -> shard_obj)
        self._cache = OrderedDict()
        
        self.geom_scale = get_unit_conversion(job_config.data["geom_unit"], "bohr")
        self.label_scale = get_unit_conversion(job_config.data["label_unit"], job_config.data["output_unit"])
        self.base_label_scale = get_unit_conversion(job_config.data["base_label_unit"], job_config.data["output_unit"])
        self.forces_scale = get_unit_conversion(job_config.data["forces_unit"], job_config.data["output_forces_unit"])

        self.ndim = job_config.data["ndim"]
        self.padsize = job_config.data["edge_padding_size"]
        self.max_neighbors = job_config.data["max_neighbors"]
        # currently hard-coded for g-xTB.
        self.metadata_1body_so3 = metadata_1body_so3 or torch.LongTensor([16, 0, 8, 0, 4, 0, 0, 0, 0, 0]) * self.ndim
        self.metadata_2body_so3 = metadata_2body_so3 or torch.LongTensor([1, 0, 1, 0, 1, 0, 0, 0, 0, 0])

        self.f_num_channels_1d = self.metadata_1body_so3.sum().item()
        self.f_out_rep_layout = torch.nn.Parameter(
            O3Tensor.generate_rep_layout_1d_(self.metadata_1body_so3), requires_grad=False
        )
        self.f_metadata = self.metadata_1body_so3.unsqueeze(0)
        self.ao_in_rep_dims = (2, 3)
        self.ao_in_num_channels_1d = self.metadata_2body_so3.sum().item()
        self.ao_in_out_rep_layout = torch.nn.Parameter(
            O3Tensor.generate_rep_layout_1d_(self.metadata_2body_so3), requires_grad=False
        )
        self.ao_in_metadata = self.metadata_2body_so3.unsqueeze(0).repeat(2, 1)
    

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)

    def _get_shard(self, shard_dir):
        sh = self._cache.get(shard_dir)
        if sh is not None:
            # mark as most recently used
            self._cache.move_to_end(shard_dir)
            return sh

        # open new shard mmaps
        sh = open_shard_mmap(shard_dir)
        self._cache[shard_dir] = sh
        self._cache.move_to_end(shard_dir)

        # evict least-recently-used until within limit
        while len(self._cache) > self.cache_shards:
            self._cache.popitem(last=False)

        return sh

    def _sample_from_shard(self, sh, i):
        a0, a1 = sh["atom_ptr"][i], sh["atom_ptr"][i+1]
        ao0, ao1 = sh["ao_ptr"][i], sh["ao_ptr"][i+1]
        nats = int(a1 - a0)
        
        # Check if data is already in torch format (much faster)
        return {
            "name": f"mol_{self.mode}_{sh['shard_name']}_{i:04d}",
            
            "pos": sh["pos"][a0:a1] * self.geom_scale,
            "z": sh["z"][a0:a1],
            "forces": sh["forces"][a0:a1] * self.forces_scale,
            "atom_f": sh["atom_f"][a0:a1],
            
            # Scalars - convert now since they're tiny (copy to avoid non-writable warning)
            "charge": torch.from_numpy(sh["charge"][i].copy()),
            "spin": torch.from_numpy(sh["spin"][i].copy()),
            "label": torch.from_numpy(sh["label"][i].copy()) * self.label_scale,
            "base_label": torch.from_numpy(sh["base_label"][i].copy()) * self.base_label_scale,
            
            "ao_in_content": sh["ao_in_content"][ao0:ao1],
            "ao_in_mask": sh["ao_in_mask"][a0:a1, ...],
            "unit_vec": sh["unit_vec"][a0:a1, :],
            "verlet_mask": sh["verlet_mask"][a0:a1, :nats],
            "n_atoms": nats,
            "n_aos": int(ao1 - ao0),
        }
    
    def _get_rank_shard_dirs(self):
        shard_dirs = self.all_shard_dirs.copy()
        if self.shuffle_shards:
            rng = random.Random(self.seed + 1000 * self.local_rank + self.epoch)
            rng.shuffle(shard_dirs)
        return shard_dirs

    def __iter__(self):
        shard_dirs = self._get_rank_shard_dirs()
        wi = get_worker_info()
        if wi is not None:
            # split this rank's shard list across workers to avoid duplicated data
            shard_dirs = shard_dirs[wi.id::wi.num_workers]

        batch = []

        for shard_idx, shard_dir in enumerate(shard_dirs):
            sh = self._get_shard(shard_dir)

            # 1. not binned batch (default)
            if not self.binned_batch:
                n_mols = sh["n_mols"]
                order = list(range(n_mols))

                if self.shuffle_within:
                    rng = random.Random(self.seed + self.epoch + shard_idx)
                    rng.shuffle(order)

                for i in order:
                    batch.append(self._sample_from_shard(sh, i))
                    if len(batch) == self.mb_size:
                        yield self.batcher(batch)
                        batch = []

            # 2. binned batch
            else:
                natoms = np.asarray(sh["n_atoms"])
                n_mols = len(natoms)
                sorted_idx = np.argsort(natoms)
                chunks = [chunk.copy() for chunk in np.array_split(sorted_idx, self.mb_size)]

                if self.shuffle_within:
                    rng = random.Random(self.seed + self.epoch + shard_idx)
                    for chunk in chunks:
                        chunk_list = chunk.tolist()
                        rng.shuffle(chunk_list)
                        chunk[:] = chunk_list

                max_chunk_len = max(len(chunk) for chunk in chunks)

                for i in range(max_chunk_len):
                    # collect one item from each chunk if available
                    indices = [chunk[i] for chunk in chunks if i < len(chunk)]

                    # if there are leftovers from previous shard, fill them first
                    for idx in indices:
                        batch.append(self._sample_from_shard(sh, int(idx)))
                        if len(batch) == self.mb_size:
                            yield self.batcher(batch)
                            batch = []

        if batch and not self.drop_last:
            yield self.batcher(batch)
        
    
    def batcher(self, batch):
        batch_size = len(batch)
        # Pre-compute total sizes
        total_atoms = sum(f["n_atoms"] for f in batch)
        total_aos = sum(f["n_aos"] for f in batch)
        
        # Scalars - these are already torch tensors from _sample_from_shard
        chrg = torch.stack([f["charge"] for f in batch], dim=0)
        spin = torch.stack([f["spin"] for f in batch], dim=0)
        label = torch.stack([f["label"] for f in batch], dim=0)
        base_label = torch.stack([f["base_label"] for f in batch], dim=0)
        
        # Get shapes from first sample
        atom_f_shape = batch[0]["atom_f"].shape[1:]
        ao_in_mask_shape = batch[0]["ao_in_mask"].shape[1:]
        unit_vec_shape = batch[0]["unit_vec"].shape[1:]
        
        # Pre-allocate large tensors
        atom_f_raw = torch.empty((total_atoms, *atom_f_shape), dtype=torch.float32)
        ao_in_mask_raw = torch.empty((total_atoms, *ao_in_mask_shape), dtype=torch.bool)
        pos_raw = torch.empty((total_atoms, 3), dtype=torch.float32)
        forces_raw = torch.empty((total_atoms, 3), dtype=torch.float32)
        z_raw = torch.empty(total_atoms, dtype=torch.long)
        unit_vec_raw = torch.empty((total_atoms, *unit_vec_shape), dtype=torch.float32)
        ao_in_content_raw = torch.empty((total_aos, self.ndim), dtype=torch.float32)
        
        atom_offset = 0
        ao_offset = 0
        verlet_masks = []
        batch_num_nodes = []
        
        for f in batch:
            n_atoms = f["n_atoms"]
            n_aos = f["n_aos"]
            end_atom = atom_offset + n_atoms
            end_ao = ao_offset + n_aos
            
            # Convert from numpy to torch
            atom_f_raw[atom_offset:end_atom].copy_(torch.from_numpy(f["atom_f"]))
            ao_in_mask_raw[atom_offset:end_atom].copy_(torch.from_numpy(f["ao_in_mask"]))
            pos_raw[atom_offset:end_atom].copy_(torch.from_numpy(f["pos"]))
            forces_raw[atom_offset:end_atom].copy_(torch.from_numpy(f["forces"]))
            z_raw[atom_offset:end_atom].copy_(torch.from_numpy(f["z"]))
            unit_vec_raw[atom_offset:end_atom].copy_(torch.from_numpy(f["unit_vec"]))
            ao_in_content_raw[ao_offset:end_ao].copy_(torch.from_numpy(f["ao_in_content"]))
            
            verlet_masks.append(torch.from_numpy(f["verlet_mask"]))
            batch_num_nodes.append(n_atoms)
            
            atom_offset = end_atom
            ao_offset = end_ao
        
        batch_num_nodes = torch.LongTensor(batch_num_nodes)
        
        # Wrap in O3Tensor
        atom_f = O3Tensor(
            atom_f_raw,
            rep_dims=(1,),
            metadata=self.f_metadata,
            num_channels=(self.f_num_channels_1d,),
            rep_layout=(self.f_out_rep_layout.data,),
        )
        
        ao_in_mask = O3Tensor(
            ao_in_mask_raw,
            rep_dims=self.ao_in_rep_dims,
            metadata=self.ao_in_metadata,
            num_channels=(self.ao_in_num_channels_1d, self.ao_in_num_channels_1d),
            rep_layout=(self.ao_in_out_rep_layout.data, self.ao_in_out_rep_layout.data),
        )
        
        lr_vl = VerletList().batch_sharded(
            verlet_masks=verlet_masks,
            padding_size=self.padsize,
            batch_num_nodes=batch_num_nodes,
            one_body_data={
                "ao_in_content": ao_in_content_raw,
                "atomic_numbers": z_raw,
                "charge": chrg,
                "atom_f": atom_f,
                "coordinates_xyz": pos_raw,
            },
            two_body_data={
                "ao_in_mask": ao_in_mask,
                "ao_in": None,
                "unit_vec": unit_vec_raw,
            },
        )
        
        return MolFeature(
            name=[f["name"] for f in batch],
            spin=spin,
            charge=chrg,
            label=label,
            base_label=base_label,
            forces=forces_raw,
            lr_vl=lr_vl,
            batched=True,
            natoms=batch_num_nodes,
            nats=total_atoms,
        )