import torch
import torch.nn as nn

class ElementShift(nn.Module):
    """Performs element-wise shift to the outputs"""

    def __init__(
        self,
        pre_idx=list(range(1, 119)),
        pre_val=torch.zeros(118),
        freeze=False,
    ):
        super().__init__()
        pretrained = torch.zeros(120, dtype=torch.float64)
        pretrained[pre_idx] = pre_val.double()
        self.shifts = nn.Embedding.from_pretrained(
            pretrained.unsqueeze(1), freeze=freeze
        )

    def forward(self, elenums):
        return self.shifts(elenums)

    def load(
        self,
        pre_idx,
        pre_val,
        dim=None,
        freeze=False,
    ):
        if dim is None:
            pretrained = torch.zeros(120, dtype=torch.float64)
            pretrained[pre_idx] = pre_val
            self.shifts = nn.Embedding.from_pretrained(
                pretrained.unsqueeze(1), freeze=freeze
            )
        else:
            pretrained = torch.zeros(120, dim, dtype=torch.float64)
            pretrained[pre_idx] = pre_val
            self.shifts = nn.Embedding.from_pretrained(pretrained, freeze=False)
            
class ChargeShift(nn.Module):
    """
    Charge-wise shift, shifts are specific to each charge, with `torch.nn.Embedding`.
    Separated with ElementShift in case it changes (e.g. to a linear layer).
    """
    
    def __init__(
        self,
        max_charge=10,
        pre_val=torch.zeros(21),
        freeze=False,
    ):
        assert len(pre_val) == 2 * max_charge + 1
        super().__init__()
        self.max_charge = max_charge
        pretrained = torch.zeros(2 * max_charge + 1, dtype=torch.float64)
        if pre_val is not None:
            pretrained = pre_val.double()
        self.shifts = nn.Embedding.from_pretrained(pretrained.unsqueeze(1), freeze=False)
        
    def forward(self, charge):
        return self.shifts(charge.long() + self.max_charge)

    def load(
        self,
        max_charge,
        pre_val,
        freeze=False,
    ):
        assert len(pre_val) == 2 * max_charge + 1
        pretrained = pre_val
        self.shifts = nn.Embedding.from_pretrained(pretrained.unsqueeze(1), freeze=freeze)

class Normalizer(nn.Module):
    def __init__(self, mean, std, eps=1e-5):
        super().__init__()
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)
        self.register_buffer("eps", torch.tensor(eps))
        
    def transform(self, x):
        return (x - self.mean) / (self.std + self.eps)
    
    def inverse_transform(self, x):
        return x * (self.std + self.eps) + self.mean
    
    @staticmethod
    def from_dataset(dataset):
        labels = torch.zeros(len(dataset))
        for i, feat in enumerate(dataset):
            labels[i] = feat.label
        mean = labels.mean()
        std = labels.std()
        return Normalizer(mean, std)
