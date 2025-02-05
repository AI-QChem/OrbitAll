import torch
import numpy as np
from tqdm import tqdm
from torch.utils.data import Dataset
from torch_geometric.data import Data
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
        batch=None,
        **kwargs,
    ):
        super().__init__()
        self.name = name
        self.z = z
        self.pos = pos
        self.charge = charge
        self.spin = spin
        self.label = label
        self.batch = batch
        for key, value in kwargs.items():
            setattr(self, key, value)
    
    def get_label(self):
        return self.label
    
    def to(self, device):
        for key, value in self.__dict__.items():
            if hasattr(value, "to"):
                setattr(self, key, value.to(device))
        return self

    def detach(self):
        for key, value in self.__dict__.items():
            if hasattr(value, "detach"):
                setattr(self, key, value.detach())
        return self
    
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
    def edge_index(self):
        return self.radius_edge_index
    
    @edge_index.setter
    def edge_index(self, value):
        self.radius_edge_index = value
        
class MolDataset(Dataset):
    def __init__(self, config, mode="train", name=None, load_file=False):
        self.config = config
        if name is None:
            name = self.config["name"]
        self.name = name
        self.mode = mode
        self.datafiles = self.config["datafiles"]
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
        
        self.features = []
        if load_file:
            self._from_files(self.datafiles)
        
    def __getitem__(self, index):
        return self.features[index]
    
    def __len__(self):
        return len(self.features)
    
    def _from_files(self, file_paths):
        for file_path in file_paths:
            if file_path.endswith(".pt"):
                new_feats = torch.load(file_path)
                new_feats = [MolFeature.from_dict(feat) for feat in new_feats]
            elif file_path.endswith(".hdf5"):
                new_feats = self._from_hdf5(file_path)
            else:
                raise ValueError("Invalid file extension.")
        
            self.features.extend(new_feats)
        
        if len(self.features) > self.size:
            np.random.shuffle(self.features)
            self.features = self.features[:self.size]
            
    def _from_hdf5(self, file_path):
        file = h5py.File(file_path, "r")
        assert self.mode in file.keys(), "Mode {} not found in file {}".format(self.mode, file_path)
        
        new_feats = []
        
        # geometry in bohr
        pos_scale = get_unit_conversion("bohr", self.geom_unit)
        label_scale = get_unit_conversion(self.label_unit, self.output_unit)
        
        mol_ids = file[self.mode].keys()
        for mol in mol_ids:
            geo_ids = file[self.mode][mol].keys()
            for geo in geo_ids:
                feat = file[self.mode][mol][geo]
                molfeat = MolFeature(
                    name=f"{mol}_{geo}",
                    z=torch.LongTensor(feat["atomic_numbers"][()]),
                    pos=torch.DoubleTensor(feat["geometry_bohr"][()]) * pos_scale,
                    charge=torch.DoubleTensor([feat["charge"][()]]) if "charge" in feat else torch.DoubleTensor([0]),
                    spin=torch.DoubleTensor([feat["net_spin"][()]]) if "net_spin" in feat else torch.DoubleTensor([0]),
                    label=torch.DoubleTensor([feat[self.config["label"]][()]]) * label_scale,
                )
                new_feats.append(molfeat)

        file.close()
        return new_feats
                
    def get_subset(self, filter_fn, name=None):
        if name is None:
            name = self.name
        return MolDataset(
            self.config,
            mode=self.mode,
            name=name,
            features=[feat for feat in self.features if filter_fn(feat)],
            load_file=False
        )
    
    def save_to_dict(self, file_path=None):
        if file_path is None:
            file_path = f"{self.name}.pt"
        torch.save([feat.to_dict() for feat in self.features], file_path)
    
    def batcher(self, features):
        name = [f.name for f in features]
        z = torch.concat([f.z for f in features], dim=0)
        pos = torch.concat([f.pos for f in features], dim=0)
        charge = torch.stack([f.charge for f in features], dim=0)
        spin = torch.stack([f.spin for f in features], dim=0)
        label = torch.stack([f.label for f in features], dim=0)
         
        batched = MolFeature(
            name=name,
            z=z,
            pos=pos,
            charge=charge,
            spin=spin,
            label=label,
        )
        batched.batched = True
        return batched

class OrbSpinDataset(MolDataset):
    def __init__(self, config, mode="train", name=None, load_file=False, show_tqdm=False):
        super().__init__(config, mode, name, load_file=False)
        self.show_tqdm = show_tqdm
        if load_file:
            self._from_files(self.datafiles)
        
        from models.orbspin.models import o3
        from models.orbspin.config import AOConfig
        self.graphgen = o3.GraphLoader(AOConfig(
            ndim=config["ndim"],
            edim=config["edim"],
            one_body_features=config["one_body_features"],
            two_body_features=config["two_body_features"],
            edge_cutoffs=config["edge_cutoffs"],
        ), load_onebody=False)
        
        self.sym_dict = {
            1: "H",
            6: "C",
            7: "N",
            8: "O",
            9: "F",
        }
    
    def _from_files(self, file_paths):
        suffix = [f.split(".")[-1] for f in file_paths]
        if any(s == "pt" for s in suffix):
            assert len(file_paths) == 1, "Only one .pt file is allowed"
            file_path = file_paths[0]
            new_feats = torch.load(file_path)
            new_feats = [MolFeature.from_dict(feat) for feat in new_feats]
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
        
        pos_scale = get_unit_conversion("bohr", self.geom_unit)
        label_scale = get_unit_conversion(self.label_unit, self.output_unit)
        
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
                pos=torch.DoubleTensor(feat["geometry_bohr"][()]) * pos_scale,
                charge=torch.DoubleTensor([feat["charge"][()]]) if "charge" in feat else torch.DoubleTensor([0]),
                spin=torch.DoubleTensor([feat["net_spin"][()]]) if "net_spin" in feat else torch.DoubleTensor([0]),
                label=torch.DoubleTensor([feat[self.config["label"]][()]]) * label_scale,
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

    def batcher(self, features):
        batched = MolFeature(
            name=[f.name for f in features],
            # pos=torch.stack([f.pos for f in features], dim=0),
            charge=torch.stack([f.charge for f in features], dim=0),
            spin=torch.stack([f.spin for f in features], dim=0),
            label=torch.stack([f.label for f in features], dim=0),
            lr_vl=VerletList.batch([f.lr_vl for f in features]),
        )
        batched.batched = True
        return batched