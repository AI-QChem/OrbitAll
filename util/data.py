import torch
from torch.utils.data import Dataset

class MolFeature:

    def __init__(
        self,
        z=None,
        pos=None,
        charge=torch.tensor([0]),
        spin=torch.tensor([0]),
        label=None,
        **kwargs,
    ):
        self.z = z
        self.pos = pos
        self.charge = charge
        self.spin = spin
        self.label = label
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

class MolDataset(Dataset):
    def __init__(self, config, mode="train", name=None):
        self.config = config
        if name is None:
            name = self.config["name"]
        self.name = name
        self.mode = mode
        self.datafile = self.config["datafile"]
        if mode == "train":
            self.size = self.config["train_size"]
        elif mode == "val":
            self.size = self.config["val_size"]
        elif mode == "test":
            self.size = self.config["test_size"]
            
        self.label_unit = self.config["label_unit"]
        self.output_unit = self.config["output_unit"]
        self.geom_unit = self.config["geom_unit"]
        
        self.features = []
        
    def __getitem__(self, index):
        return self.features[index]
    
    def __len__(self):
        return len(self.features)
    
    def from_file(self, file_path):
        if file_path.endswith(".pt"):
            new_feats = torch.load(file_path).features
        elif file_path.endswith(".hdf5"):
            raise NotImplementedError("HDF5 files are not supported yet.")
        else:
            raise ValueError("Invalid file extension.")
        
        self.features.extend(new_feats)
        
        # TODO: cut features with need.
    
    def get_subset(self, filter_fn, name=None):
        if name is None:
            name = self.name
        return MolDataset(
            self.config,
            mode=self.mode,
            name=name,
            features=[feat for feat in self.features if filter_fn(feat)]
        )
    
    def batcher(self, features):
        z = torch.stack([f.z for f in features], dim=0)
        pos = torch.stack([f.pos for f in features], dim=0)
        charge = torch.stack([f.charge for f in features], dim=0)
        spin = torch.stack([f.spin for f in features], dim=0)
        label = torch.stack([f.label for f in features], dim=0)
        # ...
        batched = MolFeature(z=z, pos=pos, charge=charge, spin=spin, label=label)
        batched.batched = True
        return batched
            