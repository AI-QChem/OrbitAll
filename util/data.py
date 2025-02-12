import torch
import numpy as np
from tqdm import tqdm
from torch.utils.data import Dataset
from torch_geometric.data import Data
from torch_geometric.nn import radius_graph
import h5py

from .utilities import get_unit_conversion
from torch_gauge.verlet_list import VerletList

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
        **kwargs,
    ):
        super().__init__()
        self.name = name
        self.z = z
        self.pos = pos
        self.charge = charge
        self.spin = spin
        self.label = label
        self.base_label = base_label
        self.batch = batch
        self.edge_index = edge_index
        for key, value in kwargs.items():
            setattr(self, key, value)
    
    def get_label(self, delta_learning=False):
        if delta_learning:
            return self.label - self.base_label
        else:
            return self.label
    
    def to(self, device):
        for key, value in self.to_dict().items():
            if hasattr(value, "to"):
                setattr(self, key, value.to(device))
        return self

    def detach(self):
        for key, value in self.to_dict().items():
            if hasattr(value, "detach"):
                setattr(self, key, value.detach())
        return self
    
    @property
    def nats(self):
        return len(self.z)
    
    @property
    def natoms(self):
        if self.batched:
            return torch.LongTensor([(self.batch == i).sum().item() for i in range(self.batch.max().item() + 1)])
        else:
            return len(self.z)
    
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
    
    @property
    def radius_edge_index(self):
        return self.edge_index
    
    @radius_edge_index.setter
    def radius_edge_index(self, value):
        self.edge_index = value
    
        
class MolDataset(Dataset):
    def __init__(
        self,
        job_config,
        mode="train",
        name=None,
        features=None,
        load_file=False,
        delta_learning=False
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
        self.features = []
        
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
                new_feats = self._from_hdf5(file_path)
            else:
                raise ValueError("Invalid file extension.")
            self.features += new_feats
        
        if len(self.features) > self.size:
            np.random.shuffle(self.features)
            self.features = self.features[:self.size]
    
    def _from_pt(self, file_path):
        dataset = torch.load(file_path)
        assert dataset["mode"] == self.mode, "Modes must match: {} != {}".format(dataset["mode"], self.mode)
        geom_scale = get_unit_conversion(dataset["geom_unit"], self.geom_unit)
        label_scale = get_unit_conversion(dataset["label_unit"], self.output_unit)
        if self.delta_learning:
            base_label_scale = get_unit_conversion(dataset["label_unit"], self.base_label_unit)
        
        new_feats = []
        
        for feat in dataset["data"]:
            feat["pos"] *= geom_scale
            feat["label"] *= label_scale
            if self.delta_learning:
                feat["base_label"] *= base_label_scale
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
            base_label_scale = get_unit_conversion(self.base_label_unit, self.base_label_unit)
        
        mol_ids = file[self.mode].keys()
        for mol in mol_ids:
            geo_ids = file[self.mode][mol].keys()
            for geo in geo_ids:
                feat = file[self.mode][mol][geo]
                molfeat = MolFeature(
                    name=f"{mol}_{geo}",
                    z=torch.LongTensor(feat["atomic_numbers"][()]),
                    pos=torch.FloatTensor(feat["geometry_bohr"][()]) * geom_scale,
                    charge=torch.FloatTensor([feat["charge"][()]]) if "charge" in feat else torch.FloatTensor([0]),
                    spin=torch.FloatTensor([feat["net_spin"][()]]) if "net_spin" in feat else torch.FloatTensor([0]),
                    label=torch.FloatTensor([feat[self.config["label"]][()]]) * label_scale,
                    base_label=torch.FloatTensor([feat[self.config["base_label"]][()]]) * base_label_scale if self.delta_learning else None,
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
            delta_learning=self.delta_learning
        )
    
    def save_to_dict(self, file_path=None):
        if file_path is None:
            file_path = f"{self.name}.pt"
        torch.save([feat.to_dict() for feat in self.features], file_path)
    
    def batcher(self, feats):
        name = [f.name for f in feats]
        z = torch.concat([f.z for f in feats], dim=0)
        pos = torch.concat([f.pos for f in feats], dim=0)
        charge = torch.concat([f.charge for f in feats], dim=0)
        spin = torch.concat([f.spin for f in feats], dim=0)
        label = torch.stack([f.label for f in feats], dim=0)
        batch = torch.concat([torch.ones(len(f.z)) * i for i, f in enumerate(feats)]).long()
        
        edge_index = None
        if feats[0].edge_index is not None:
            head = 0
            edge_index = torch.zeros(2, 0, dtype=torch.int64)
            for f in feats:
                edge_index = torch.cat([edge_index, f.edge_index + head], dim=1)
                head += len(f.z)
        
        if self.delta_learning:
            base_label = torch.stack([f.base_label for f in feats], dim=0)
        else:
            base_label = None

        if self.model_name == "NequIP":
            label = label.double()
            base_label = base_label.double() if base_label is not None else None
        
        batched = MolFeature(
            name=name,
            z=z,
            pos=pos,
            charge=charge,
            spin=spin,
            label=label,
            base_label=base_label,
            batch=batch,
            edge_index=edge_index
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
        nmol = len(feats)
        head = 0
        for i in range(nmol):
            nat = feats[i].nats
            batch_seg_mol = torch.tensor(
                [i for _ in range(nat)],
                dtype=torch.int64
            )
            if i == 0:
                z = feats[i].z
                charge = feats[i].charge
                spin = feats[i].spin
                pos = feats[i].pos
                idx_i = feats[i].idx_i
                idx_j = feats[i].idx_j
                label = feats[i].label
                batch_seg = batch_seg_mol
            else:
                z = torch.cat([z, feats[i].z])
                charge = torch.cat([charge, feats[i].charge])
                spin = torch.cat([spin, feats[i].spin])
                pos = torch.cat([pos, feats[i].pos])
                idx_i = torch.cat([idx_i, feats[i].idx_i + head])
                idx_j = torch.cat([idx_j, feats[i].idx_j + head])
                label = torch.cat([label, feats[i].label])
                batch_seg = torch.cat([batch_seg, batch_seg_mol])
            head += nat
        return MolFeature(
            z=z, charge=charge, spin=spin, pos=pos,
            label=label.unsqueeze(-1), idx_i=idx_i, idx_j=idx_j, batch_seg=batch_seg
        )

class OrbSpinDataset(MolDataset):
    def __init__(
        self,
        job_config,
        mode="train",
        name=None,
        features=None,
        load_file=False,
        show_tqdm=False,
        delta_learning=False
    ):
        super().__init__(job_config, mode, name=name, features=features, load_file=False, delta_learning=delta_learning)
        self.show_tqdm = show_tqdm
        from models.orbspin.models import o3
        from models.orbspin.config import AOConfig
        self.graphgen = o3.GraphLoader(AOConfig(
            ndim=job_config.data["ndim"],
            edim=job_config.data["edim"],
            one_body_features=job_config.data["one_body_features"],
            two_body_features=job_config.data["two_body_features"],
            edge_cutoffs=job_config.data["edge_cutoffs"],
        ), load_onebody=False)
        
        self.sym_dict = {
            1: "H",
            6: "C",
            7: "N",
            8: "O",
            9: "F",
        }
        
        if load_file:
            self._from_files(self.datafiles)
        
    
    def _from_files(self, file_paths):
        suffix = [f.split(".")[-1] for f in file_paths]
        new_feats = []
        if any(s == "pt" for s in suffix):
            assert len(file_paths) == 1, "Only one .pt file is allowed"
            file_path = file_paths[0]
            new_feats = self._from_pt(file_path)
            assert len(new_feats) == self.size, "Number of features in .pt file must match the size of the dataset"
            self.features = new_feats
        elif any(s == "hdf5" for s in suffix):
            assert all(s == "hdf5" for s in suffix), "All files must be .hdf5 files"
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
        
        np.random.shuffle(samples)
        samples = samples[:self.size]
        
        if self.show_tqdm:
            samples = tqdm(samples)
        
        geom_scale = get_unit_conversion("bohr", self.geom_unit)
        label_scale = get_unit_conversion(self.label_unit, self.output_unit)
        if self.delta_learning:
            base_label_scale = get_unit_conversion(self.base_label_unit, self.base_label_unit)
        
        new_feats = []
        
        for i, mol, geo in samples:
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
            molfeat = MolFeature(
                name=f"{mol}_{geo}",
                z=torch.LongTensor(feat["atomic_numbers"][()]),
                pos=torch.FloatTensor(feat["geometry_bohr"][()]) * geom_scale,
                charge=torch.FloatTensor([feat["charge"][()]]) if "charge" in feat else torch.FloatTensor([0]),
                spin=torch.FloatTensor([feat["net_spin"][()]]) if "net_spin" in feat else torch.FloatTensor([0]),
                label=torch.FloatTensor([feat[self.config["label"]][()]]) * label_scale,
                base_label=torch.FloatTensor([feat[self.config["base_label"]][()]]) * base_label_scale if self.delta_learning else None,
                symbols=[self.sym_dict[z] for z in feat["atomic_numbers"][()]],
                feat_2body=feat_2body,
            )
            try:
                self.graphgen(molfeat, low_memory=False)
            except RuntimeError:
                mol = mol
                geo = geo
                raise f"Failed to load graph. mol: {mol}, geo: {geo}"

            new_feats.append(molfeat)
        
        for file in files:
            file.close()

        return new_feats

    def batcher(self, feats):
        if self.delta_learning:
            base_label = torch.stack([f.base_label for f in feats], dim=0)
        else:
            base_label = None
        batched = MolFeature(
            name=[f.name for f in feats],
            z=torch.concat([f.z for f in feats], dim=0),
            # pos=torch.stack([f.pos for f in features], dim=0),
            charge=torch.concat([f.charge for f in feats], dim=0),
            spin=torch.concat([f.spin for f in feats], dim=0),
            label=torch.stack([f.label for f in feats], dim=0),
            lr_vl=VerletList.batch([f.lr_vl for f in feats]),
            batch = torch.concat([torch.ones(len(f.z)) * i for i, f in enumerate(feats)]).long(),
            base_label=base_label
        )
        batched.batched = True
        return batched