import torch
import torch.distributed as dist
import numpy as np
import os
from tqdm import tqdm
from torch_geometric.data import Data
from torch_geometric.nn import radius_graph
import h5py
from typing import List, Iterator
from torch.utils.data import Dataset, Sampler, DataLoader

from .utilities import get_unit_conversion, get_world_size, get_rank
from orbitall.models.orbitall.models import o3
from orbitall.models.orbitall.config import AOConfig
from torch_gauge.verlet_list import VerletList
from torch_gauge.o3.spherical import O3Tensor

from .constants import POSSIBLE_ELEMENTS, SYMBOLS, ATOMIC_NUMBERS

class MolFeature(Data):

    def __init__(
        self,
        name=None,
        z=None,
        pos=None,
        charge=torch.tensor([0]),
        spin=torch.tensor([0]),
        label=None,
        base_label=None,
        batch=None,
        edge_index=None,
        forces=None,
        base_forces=None,
        **kwargs,
    ):
        super().__init__()
        self.name = name
        self.z = z
        self.pos = pos
        self.charge = charge
        self.spin = spin
        if label is not None:
            self.label = label if isinstance(label, torch.Tensor) else torch.tensor(label).unsqueeze(0)
        else:
            self.label = None
        if base_label is not None:
            self.base_label = base_label if isinstance(base_label, torch.Tensor) else torch.tensor(base_label).unsqueeze(0)
        else:
            self.base_label = None
        self.batch = batch
        self.edge_index = edge_index
        self.forces = forces
        self.base_forces = base_forces
        for key, value in kwargs.items():
            setattr(self, key, value)
    
    def get_label(self, delta_learning=False, delta_forces=False, forces=False):
        if delta_learning:
            label = self.label - self.base_label
        else:
            label = self.label
        if delta_forces:
            label_forces = self.forces - self.base_forces
        else:
            label_forces = self.forces
        if forces:
            return label.float(), label_forces
        else:
            return label.float()
    
    def to(self, device):
        for key, value in self.to_dict().items():
            if hasattr(value, "to"):
                setattr(self, key, value.to(device))
            elif isinstance(value, list) and value and hasattr(value[0], "to"):
                setattr(self, key, [v.to(device) for v in value])
            elif isinstance(value, dict) and value and hasattr(next(iter(value.values())), "to"):
                setattr(self, key, {k: v.to(device) for k, v in value.items()})
        return self

    def detach(self):
        for key, value in self.to_dict().items():
            if hasattr(value, "detach"):
                setattr(self, key, value.detach())
        return self
    
    @property
    def nats(self):
        if self.z is None:
            return self.lr_vl.n_nodes
        return len(self.z)
    
    @property
    def natoms(self):
        if self.batched:
            if self.z is None:
                return self.lr_vl.batch_num_nodes
            return torch.tensor([
                (self.batch == i).sum().item() for i in range(self.batch.max().item() + 1)
            ], device=self.batch.device)
        else:
            return self.nats
    
    @property
    def atomic_numbers(self):
        return self.z
    
    @atomic_numbers.setter
    def atomic_numbers(self, value):
        self.z = value
    
    @property
    def positions(self):
        return self.pos
    
    @positions.setter
    def positions(self, value):
        self.pos = value
    
    @property
    def y(self):
        return self.label
    
    @y.setter
    def y(self, value):
        self.label = value
        
    @property
    def batch_seg(self):
        return self.batch
    
    @batch_seg.setter
    def batch_seg(self, value):
        self.batch = value
        
class MolDataset(Dataset):
    def __init__(
        self,
        job_config,
        mode="train",
        name=None,
        features=None,
        load_file=False,
        delta_learning=False,
        delta_forces=False,
    ):
        super().__init__()
        self.job_config = job_config
        self.config = job_config.data
        self.model_name = job_config.model["name"]  
        if name is None:
            if "name" in self.config:
                name = self.config["name"]
            else:
                name = "unnamed"
        self.name = name
        self.mode = mode
        self.delta_learning = delta_learning
        self.forces = job_config.forces
        if delta_forces:
            assert self.forces, "Forces must be provided for delta learning of forces."
        self.delta_forces = delta_forces
        self.datafiles = self.config[f"{self.mode}_datafiles"]
        if mode == "train":
            self.size = self.config["train_size"]
        elif mode == "val":
            self.size = self.config["val_size"]
        elif mode == "test":
            self.size = self.config["test_size"]
        else:
            raise ValueError("Invalid mode: {}".format(mode))
        
        self.label_unit = self.config["label_unit"]
        self.output_unit = self.config["output_unit"]
        self.geom_unit = self.config["geom_unit"]
        if delta_learning and "base_label_unit" in self.config:
            self.base_label_unit = self.config["base_label_unit"]
        else:
            self.base_label_unit = self.config["label_unit"]
        if self.forces:
            self.forces_unit = self.config["forces_unit"]
            self.output_forces_unit = self.config["output_forces_unit"]
            if delta_forces:
                self.base_forces_unit = self.config["base_forces_unit"]
            else:
                self.base_forces_unit = self.forces_unit
        else:
            self.forces_unit = None
            self.output_forces_unit = None
            self.base_forces_unit = None
        self.features = []
        
        if hasattr(self.job_config, "solvents") and self.job_config.solvents is not None:
            self.solvents_idx = { solvent: i for i, solvent in enumerate(self.job_config.solvents) }
        else:
            self.solvents_idx = None
        
        if features is not None:
            self.features = features
        
        if load_file:
            self._from_files(self.datafiles)
        
        if "prepare_edges" in self.config:
            if self.config["prepare_edges"]:
                self._prepare_edges()
        
    def __getitem__(self, index):
        return self.features[index]
    
    def __len__(self):
        return len(self.features)
    
    def _prepare_edges(self, cutoff=None):
        if cutoff is None:
            cutoff = self.config["cutoff"]
        for feat in self.features:
            if feat.edge_index is None:
                feat.edge_index = radius_graph(feat.pos, r=cutoff)
    
    def _from_files(self, file_paths):
        # TODO: make this more efficient
        for file_path in file_paths:
            new_feats = []
            if file_path.endswith(".pt"):
                new_feats = self._from_pt(file_path)
            elif file_path.endswith(".hdf5"):
                # raise ValueError("HDF5 files are not supported for MolDataset.")
                new_feats = self._from_hdf5(file_path)
            else:
                raise ValueError("Invalid file extension.")
            self.features += new_feats
        
        if len(self.features) > self.size:
            np.random.shuffle(self.features)
            self.features = self.features[:self.size]
    
    def _from_pt(self, file_path, load_lr_vl=False):
        dataset = torch.load(file_path)
        assert dataset["mode"] == self.mode, "Modes must match: {} != {}".format(dataset["mode"], self.mode)
        geom_scale = get_unit_conversion(dataset["geom_unit"], self.geom_unit)
        label_scale = get_unit_conversion(dataset["label_unit"], self.output_unit)
        if self.delta_learning:
            base_label_scale = get_unit_conversion(dataset["label_unit"], self.output_unit)
        if self.forces:
            forces_scale = get_unit_conversion(dataset["forces_unit"], self.output_forces_unit)
            if self.delta_forces:
                base_forces_scale = get_unit_conversion(dataset["base_forces_unit"], self.output_forces_unit)
        new_feats = []
        
        for feat in dataset["data"]:
            feat["pos"] *= geom_scale
            feat["label"] *= label_scale
            if self.delta_learning:
                feat["base_label"] *= base_label_scale
            if self.forces:
                feat["forces"] *= forces_scale
                if self.delta_forces:
                    feat["base_forces"] *= base_forces_scale
            if "lr_vl" in feat and not load_lr_vl:
                del feat["lr_vl"]
            new_feats.append(MolFeature.from_dict(feat))
        
        return new_feats
            
    def _from_hdf5(self, file_path):
        file = h5py.File(file_path, "r")
        assert self.mode in file.keys(), "Mode {} not found in file {}".format(self.mode, file_path)
        
        new_feats = []
        
        # geometry in bohr
        geom_scale = get_unit_conversion("bohr", self.geom_unit)
        label_scale = get_unit_conversion(self.label_unit, self.output_unit)
        if self.delta_learning:
            base_label_scale = get_unit_conversion(self.base_label_unit, self.output_unit)
        if self.forces:
            forces_scale = get_unit_conversion(self.forces_unit, self.output_forces_unit)
            if self.delta_forces:
                base_forces_scale = get_unit_conversion(self.base_forces_unit, self.output_forces_unit)
        solvent_str = feat["solvent"][()] if "solvent" in feat else None
        if isinstance(solvent_str, bytes):
            solvent_str = solvent_str.decode("utf-8")
        
        mol_ids = file[self.mode].keys()
        for mol in mol_ids:
            geo_ids = file[self.mode][mol].keys()
            for geo in geo_ids:
                feat = file[self.mode][mol][geo]
                atomic_numbers = torch.LongTensor(feat["atomic_numbers"][()])
                nats = len(atomic_numbers)
                molfeat = MolFeature(
                    name=f"{mol}_{geo}",
                    z=atomic_numbers,
                    pos=torch.FloatTensor(feat["geometry_bohr"][()]) * geom_scale,
                    charge=torch.FloatTensor([feat["charge"][()]]) if "charge" in feat else torch.FloatTensor([0]),
                    spin=torch.FloatTensor([feat["net_spin"][()]]) if "net_spin" in feat else torch.FloatTensor([0]),
                    label=torch.DoubleTensor([feat[self.config["label"]][()]]) * label_scale,
                    base_label=torch.DoubleTensor([feat[self.config["base_label"]][()]]) * base_label_scale if self.delta_learning else None,
                    forces=torch.FloatTensor(feat[self.config["force_label"]][()]) * forces_scale if self.forces else None,
                    base_forces=torch.FloatTensor(feat[self.config["base_force_label"]][()]) * base_forces_scale if self.delta_forces else None,
                    solvent=torch.LongTensor([self.solvents_idx[solvent_str]] * nats) if self.solvents_idx is not None and solvent_str is not None else None,
                )
                new_feats.append(molfeat)
        
        file.close()
        return new_feats
                
    def get_subset(self, filter_fn, name=None):
        if name is None:
            name = self.name
        return self.__class__(
            self.job_config,
            mode=self.mode,
            name=name,
            features=[feat for feat in self.features if filter_fn(feat)],
            load_file=False,
            delta_learning=self.delta_learning,
            delta_forces=self.delta_forces,
        )
    
    def save_to_dict(self, file_path=None):
        if file_path is None:
            file_path = f"{self.name}.pt"
        torch.save([feat.to_dict() for feat in self.features], file_path)
    
    def batcher(self, feats):
        if len(feats) == 1:
            return feats[0]
        edge_index = None
        if feats[0].edge_index is not None:
            head = 0
            edge_index = torch.zeros(2, 0, dtype=torch.int64)
            for f in feats:
                edge_index = torch.cat([edge_index, f.edge_index + head], dim=1)
                head += len(f.z)
        
        dtype = torch.float32
        label = torch.stack([f.label for f in feats], dim=0).to(dtype)
        base_label = torch.stack([f.base_label for f in feats], dim=0).to(dtype) if self.delta_learning else None
        forces = torch.concat([f.forces for f in feats], dim=0) if self.forces else None
        base_forces = torch.concat([f.base_forces for f in feats], dim=0) if self.delta_forces else None
        solvent = torch.concat([f.solvent for f in feats], dim=0) if hasattr(feats[0], "solvent") and feats[0].solvent is not None else None
        
        batched = MolFeature(
            name=[f.name for f in feats],
            z=torch.concat([f.z for f in feats], dim=0),
            pos=torch.concat([f.pos for f in feats], dim=0),
            charge=torch.concat([f.charge for f in feats], dim=0),
            spin=torch.concat([f.spin for f in feats], dim=0),
            batch=torch.concat([torch.ones(len(f.z)) * i for i, f in enumerate(feats)]).long(),
            label=label,
            base_label=base_label,
            forces=forces,
            base_forces=base_forces,
            edge_index=edge_index,
            solvent=solvent,
        )
        batched.batched = True
        return batched
    
class SpookyNetDataset(MolDataset):
    def __init__(self, job_config, mode="train", name=None, features=None, load_file=False, delta_learning=False):
        super().__init__(job_config, mode, name=name, features=features, load_file=load_file, delta_learning=delta_learning)
        self._postprocess_dataset_spookynet()

    def _postprocess_dataset_spookynet(self):
        for feat in self.features:
            idx_i, idx_j = self._get_neighborlists(feat.nats)
            feat.idx_i = idx_i
            feat.idx_j = idx_j

    @staticmethod
    def _get_neighborlists(nats):
        idx = torch.arange(nats, dtype=torch.int64)
        idx_i = idx.view(-1, 1).expand(-1, nats).reshape(-1)
        idx_j = idx.view(1, -1).expand(nats, -1).reshape(-1)
        mask = idx_i != idx_j  # Ensure same mask for both
        return idx_i[mask], idx_j[mask]
    

    def batcher(self, feats):
        base_batch = super().batcher(feats)
        head = 0
        for i, feat in enumerate(feats):
            nat = feat.nats
            batch_seg_mol = torch.tensor(
                [i for _ in range(nat)],
                dtype=torch.int64
            )
            if i == 0:
                idx_i = feat.idx_i
                idx_j = feat.idx_j
                batch_seg = batch_seg_mol
            else:
                idx_i = torch.cat([idx_i, feat.idx_i + head])
                idx_j = torch.cat([idx_j, feat.idx_j + head])
                batch_seg = torch.cat([batch_seg, batch_seg_mol])
            head += nat
        
        base_batch.idx_i = idx_i
        base_batch.idx_j = idx_j
        base_batch.batch_seg = batch_seg
        del base_batch.edge_index # Remove unnecessary attributes
        return base_batch

    
class OrbitAllDataset(MolDataset):
    def __init__(
        self,
        job_config,
        mode="train",
        name=None,
        features=None,
        load_file=False,
        show_tqdm=False,
        delta_learning=False,
        delta_forces=False,
        low_memory=True,
    ):
        super().__init__(job_config, mode, name=name, features=features, load_file=False, delta_learning=delta_learning, delta_forces=delta_forces)
        self.show_tqdm = show_tqdm
        
        if job_config.data.get("gxtb_data", False):
            self.gxtb_data = True
        else:
            self.gxtb_data = False
        if not self.gxtb_data:
            from orbitall.models.orbitall.models import o3
            from orbitall.models.orbitall.config import AOConfig
            self.graphgen = o3.GraphLoader(AOConfig(
                ndim=job_config.data["ndim"],
                edim=job_config.data["edim"],
                one_body_features=job_config.data["one_body_features"],
                two_body_features=job_config.data["two_body_features"],
                edge_cutoffs=job_config.data["edge_cutoffs"],
            ), load_onebody=False)
        else:
            from orbitall.models.orbitall.models import o3
            from orbitall.models.orbitall.config import AOConfig
            from orbitall.models.orbitall.config import _build_gxtb_shells_map
            self.graphgen = o3.GxTBGraphLoader(AOConfig(
                ndim=job_config.data["ndim"],
                edim=job_config.data["edim"],
                one_body_features=job_config.data["one_body_features"],
                two_body_features=job_config.data["two_body_features"],
                edge_cutoffs=job_config.data["edge_cutoffs"],
                shells_map=_build_gxtb_shells_map(),
                metadata_2body_so3=[1, 1, 1, 0, 0],
            ), load_onebody=False)
        
        self.sym_dict = { z: SYMBOLS[z] for z in POSSIBLE_ELEMENTS }
        
        if "edge_padding_size" in job_config.data:
            self.edge_padding_size = job_config.data["edge_padding_size"]
        else:
            self.edge_padding_size = 32 # default value
        if "max_neighbors" in job_config.data:
            self.max_neighbors = job_config.data["max_neighbors"]
        else:
            self.max_neighbors = None
        self.low_memory = low_memory
        
        if load_file:
            self._from_files(self.datafiles)
        
    
    def _from_files(self, file_paths):
        suffix = [f.split(".")[-1] for f in file_paths]
        new_feats = []
        if any(s == "pt" for s in suffix):
            assert len(file_paths) == 1, "Only one .pt file is allowed"
            file_path = file_paths[0]
            new_feats = self._from_pt(file_path, load_lr_vl=True)
            assert len(new_feats) == self.size, "Number of features in .pt file must match the size of the dataset"
            self.features = new_feats
        elif any(s == "hdf5" for s in suffix):
            assert all(s == "hdf5" for s in suffix), "All files must be .hdf5 files"
            # raise ValueError("HDF5 files are not supported for OrbitAllDataset.")
            new_feats = self._from_hdf5s(file_paths)
            self.features = new_feats
        else:
            raise ValueError("Invalid file extension.")
    
    
    def _from_hdf5s(self, file_paths):
        files = []
        for file_path in file_paths:
            files.append(h5py.File(file_path, "r"))
            
        samples = []
        for i, file in enumerate(files):
            if self.mode in file.keys():
                mol_ids = file[self.mode].keys()
                for mol in mol_ids:
                    geo_ids = file[self.mode][mol].keys()
                    for geo in geo_ids:
                        samples.append((i, mol, geo))
        
        # np.random.shuffle(samples)
        samples = samples[:self.size]
        
        geom_scale = get_unit_conversion("bohr", self.geom_unit)
        label_scale = get_unit_conversion(self.label_unit, self.output_unit)
        if self.delta_learning:
            base_label_scale = get_unit_conversion(self.base_label_unit, self.output_unit)
        if self.forces:
            forces_scale = get_unit_conversion(self.forces_unit, self.output_forces_unit)
            if self.delta_forces:
                base_forces_scale = get_unit_conversion(self.base_forces_unit, self.output_forces_unit)
        new_feats = []
        
        if self.gxtb_data:
            def _get_contr_coeffs(feat, natom):
                return [torch.FloatTensor(feat[f"contr_coeffs/{i}"][()]) for i in range(natom)]
                
        
        for i, mol, geo in tqdm(samples):
            feat = files[i][self.mode][mol][geo]
            feat_2body = torch.stack(
                [
                    torch.from_numpy(
                        feat[f"2body/{M}"][()].copy(),
                    )
                    for M in self.config["two_body_features"]
                ],
                dim=-1,
            )
            atomic_numbers = torch.LongTensor(feat["atomic_numbers"][()])
            nats = len(atomic_numbers)
            solvent_str = feat["solvent"][()] if "solvent" in feat else None
            if isinstance(solvent_str, bytes):
                solvent_str = solvent_str.decode("utf-8")
            solvent = torch.LongTensor([self.solvents_idx[solvent_str]] * nats) if self.solvents_idx is not None and solvent_str is not None else None
            molfeat = MolFeature(
                name=f"{mol}_{geo}",
                z=atomic_numbers,
                pos=torch.FloatTensor(feat["geometry_bohr"][()]) * geom_scale,
                charge=torch.FloatTensor([feat["charge"][()]]) if "charge" in feat else torch.FloatTensor([0]),
                spin=torch.FloatTensor([feat["net_spin"][()]]) if "net_spin" in feat else torch.FloatTensor([0]),
                label=torch.DoubleTensor([feat[self.config["label"]][()]]) * label_scale,
                base_label=torch.DoubleTensor([feat[self.config["base_label"]][()]]) * base_label_scale if self.delta_learning else None,
                forces=torch.FloatTensor(feat[self.config["force_label"]][()]) * forces_scale if self.forces else None,
                base_forces=torch.FloatTensor(feat[self.config["base_force_label"]][()]) * base_forces_scale if self.delta_forces else None,
                symbols=[self.sym_dict[z.item()] for z in atomic_numbers],
                solvent=solvent,
                contr_coeffs=_get_contr_coeffs(feat, nats) if self.gxtb_data else None,
                feat_2body=feat_2body,
            )
            try:
                self.graphgen(
                    molfeat,
                    low_memory=self.low_memory,
                    padding_size=self.edge_padding_size,
                    max_neighbors=self.max_neighbors,
                )
                del molfeat.feat_2body
                del molfeat.contr_coeffs
                del molfeat.symbols
            except RuntimeError as e:
                mol = mol
                geo = geo
                raise RuntimeError(f"Failed to load graph. mol: {mol}, geo: {geo}. {e}")

            new_feats.append(molfeat)
        
        for file in files:
            file.close()

        return new_feats

    def batcher(self, feats):
        base_batch = super().batcher(feats)
        base_batch.lr_vl = VerletList.batch([f.lr_vl for f in feats])
        return base_batch
    
class AtomCountBatchSampler(Sampler):
    """
    Batch sampler that creates batches based on atom count constraints.
    Use this with standard PyTorch DataLoader.
    """
    def __init__(self, 
                 dataset: Dataset,
                 max_atoms_per_batch: int = 5000,
                 min_molecules_per_batch: int = 1,
                 max_molecules_per_batch: int = 64,
                 shuffle: bool = True,
                 drop_last: bool = False):
        """
        Args:
            dataset: Dataset with get_atom_count() method
            max_atoms_per_batch: Maximum total atoms per batch
            min_molecules_per_batch: Minimum molecules per batch
            max_molecules_per_batch: Maximum molecules per batch
            shuffle: Whether to shuffle data
            drop_last: Whether to drop the last incomplete batch
        """
        self.dataset = dataset
        self.max_atoms_per_batch = max_atoms_per_batch
        self.min_molecules_per_batch = min_molecules_per_batch
        self.max_molecules_per_batch = max_molecules_per_batch
        self.shuffle = shuffle
        self.drop_last = drop_last
        
        # Pre-compute atom counts for efficiency
        self.atom_counts = [data.nats for data in dataset]
        
        # Generate initial batches
        self.batches = self._generate_batches()
    
    def _generate_batches(self) -> List[List[int]]:
        """Generate batches based on atom count constraints."""
        indices = list(range(len(self.dataset)))
        
        if self.shuffle:
            np.random.shuffle(indices)
        
        batches = []
        current_batch = []
        current_atoms = 0
        
        for idx in indices:
            atom_count = self.atom_counts[idx]
            
            # Check if adding this molecule would exceed limits
            would_exceed_atoms = (current_atoms + atom_count > self.max_atoms_per_batch)
            would_exceed_molecules = (len(current_batch) >= self.max_molecules_per_batch)
            
            # If we would exceed limits and have minimum molecules, start new batch
            if (would_exceed_atoms or would_exceed_molecules) and len(current_batch) >= self.min_molecules_per_batch:
                batches.append(current_batch)
                current_batch = [idx]
                current_atoms = atom_count
            else:
                current_batch.append(idx)
                current_atoms += atom_count
        
        # Handle the last batch
        if len(current_batch) >= self.min_molecules_per_batch:
            batches.append(current_batch)
        elif not self.drop_last and current_batch:
            batches.append(current_batch)
        
        return batches
    
    def __iter__(self) -> Iterator[List[int]]:
        """Iterate over batches."""
        # Regenerate batches for each epoch if shuffling
        if self.shuffle:
            self.batches = self._generate_batches()
        
        for batch in self.batches:
            yield batch
    
    def __len__(self) -> int:
        """Return number of batches."""
        return len(self.batches)

class DistributedAtomCountBatchSampler(Sampler):
    def __init__(
        self,
        dataset: Dataset,
        num_replicas: int | None = None,
        rank: int | None = None,
        shuffle: bool = True,
        drop_last: bool = False,
        seed: int = 42,
        max_atoms_per_batch: int = 5000,
        min_molecules_per_batch: int = 1,
        max_molecules_per_batch: int = 64,
    ):
        if num_replicas is None:
            if not dist.is_available():
                raise RuntimeError("Requires distributed package to be available")
            num_replicas = dist.get_world_size()
        if rank is None:
            if not dist.is_available():
                raise RuntimeError("Requires distributed package to be available")
            rank = dist.get_rank()
        if rank >= num_replicas or rank < 0:
            raise ValueError(
                f"Invalid rank {rank}, rank should be in the interval [0, {num_replicas - 1}]"
            )
        self.dataset = dataset
        self.num_replicas = num_replicas
        self.rank = rank
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.seed = seed
        self.max_atoms_per_batch = max_atoms_per_batch
        self.min_molecules_per_batch = min_molecules_per_batch
        self.max_molecules_per_batch = max_molecules_per_batch
        self.epoch = 0
        
        # Pre-compute atom counts for efficiency
        self.atom_counts = [data.nats for data in dataset]
        
        # Generate initial batches
        self.batches = self._generate_batches()
        
    def set_epoch(self, epoch: int):
        self.epoch = epoch
        if self.shuffle:
            self.batches = self._generate_batches()
    
    def _generate_batches(self) -> List[List[int]]:
        """Generate batches based on atom count constraints."""
        if self.shuffle:
            g = torch.Generator()
            g.manual_seed(self.seed + self.epoch)
            indices = torch.randperm(len(self.dataset), generator=g).tolist()
        else:
            indices = list(range(len(self.dataset)))
        
        batches = []
        current_batch = []
        current_atoms = 0

        for idx in indices:
            atom_count = self.atom_counts[idx]
            
            # Check if adding this molecule would exceed limits
            would_exceed_atoms = (current_atoms + atom_count > self.max_atoms_per_batch)
            would_exceed_molecules = (len(current_batch) >= self.max_molecules_per_batch)
            
            # If we would exceed limits and have minimum molecules, start new batch
            if (would_exceed_atoms or would_exceed_molecules) and len(current_batch) >= self.min_molecules_per_batch:
                batches.append(current_batch)
                current_batch = [idx]
                current_atoms = atom_count
            else:
                current_batch.append(idx)
                current_atoms += atom_count
        
        # Handle the last batch
        if len(current_batch) >= self.min_molecules_per_batch:
            batches.append(current_batch)
        elif not self.drop_last and current_batch:
            batches.append(current_batch)
        
        if self.drop_last:
            excess = len(batches) % self.num_replicas
            if excess > 0:
                batches = batches[:-excess]
        
        return batches[self.rank::self.num_replicas]
    
    def __iter__(self) -> Iterator:
        """Iterate over batches."""
        # Regenerate batches for each epoch if shuffling
        for batch in self.batches:
            yield batch
    
    def __len__(self) -> int:
        return len(self.batches)

def get_dataloader(dataset, config, mode="train", pin_memory=True) -> DataLoader:
    if mode == "train":
        loader_args = { "shuffle": True, "drop_last": True }
    elif mode in ["val", "test"]:
        loader_args = { "shuffle": False, "drop_last": False }
    else:
        raise ValueError(f"Invalid mode: {mode}")
    
    data_config = config.data
    distributed = config.distributed
    max_atom_batching = "max_atom_batching" in data_config and data_config["max_atom_batching"]
    
    
    if distributed and max_atom_batching:
        sampler = DistributedAtomCountBatchSampler(
            dataset,
            max_atoms_per_batch=data_config["max_atoms_per_batch"],
            min_molecules_per_batch=data_config["min_molecules_per_batch"],
            max_molecules_per_batch=data_config["max_molecules_per_batch"],
            num_replicas=get_world_size(),
            rank=get_rank(),
            shuffle=loader_args.pop("shuffle"),
            drop_last=loader_args.pop("drop_last"),
        )
        loader_args["batch_sampler"] = sampler

    elif distributed:
        sampler = torch.utils.data.DistributedSampler(
            dataset,
            num_replicas=get_world_size(),
            rank=get_rank(),
            shuffle=loader_args.pop("shuffle"),
        )
        # TODO: Check this again
        loader_args["batch_size"] = data_config["batch_size"] // get_world_size()
        loader_args["sampler"] = sampler
    
    elif max_atom_batching:
        sampler = AtomCountBatchSampler(
            dataset,
            max_atoms_per_batch=data_config["max_atoms_per_batch"],
            min_molecules_per_batch=data_config["min_molecules_per_batch"],
            max_molecules_per_batch=data_config["max_molecules_per_batch"],
            shuffle=loader_args.pop("shuffle"),
            drop_last=loader_args.pop("drop_last"),
        )
        loader_args["batch_sampler"] = sampler

    else:
        loader_args["batch_size"] = data_config["batch_size"]
    
    return DataLoader(
        dataset,
        collate_fn=dataset.batcher,
        num_workers=config.num_workers,
        pin_memory=pin_memory,
        **loader_args
    )
