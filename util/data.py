from torch.utils.data import Dataset

class MolFeature:
    pass

class MolDataset(Dataset):
    def __init__(self):
        self.normalized = False
        pass
    
    def normalize(self):
        self.normalized = True
        pass
    
