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
    def __init__(self, config, mode="train"):
        self.datafile = config.data["datafile"]
        if mode == "train":
            self.size = config.data["train_size"]
        elif mode == "val":
            self.size = config.data["val_size"]
        elif mode == "test":
            self.size = config.data["test_size"]
            
        self.label_unit = config.data["label_unit"]
        self.output_unit = config.data["output_unit"]
        self.geom_unit = config.data["geom_unit"]
        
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
    
    def collate(self, features):
        z = torch.stack([f.z for f in features], dim=0)
        pos = torch.stack([f.pos for f in features], dim=0)
        charge = torch.stack([f.charge for f in features], dim=0)
        spin = torch.stack([f.spin for f in features], dim=0)
        label = torch.stack([f.label for f in features], dim=0)
        # ...
        batched = MolFeature(z=z, pos=pos, charge=charge, spin=spin, label=label)
        batched.batched = True
        return batched
            