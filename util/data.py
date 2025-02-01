from torch.utils.data import Dataset

class MolFeature:

    def __init__(
        self,
        label=None,
        **kwargs,
    ):
        self.label = label
        for key, value in kwargs.items():
            setattr(self, key, value)
        

class MolDataset(Dataset):
    def __init__(self):
        self.normalized = False
        pass
    
    def normalize(self):
        self.normalized = True
        pass
    
