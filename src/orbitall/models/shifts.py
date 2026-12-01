import torch
import torch.nn as nn
from typing import List

class ElementShift(nn.Module):
    """Performs element-wise shift to the outputs"""

    def __init__(
        self,
        pre_idx=list(range(1, 119)),
        pre_val=torch.zeros(118),
        freeze=False,
        solvents=None,
    ):
        super().__init__()
        pretrained = torch.zeros(120, dtype=torch.float32)
        pretrained[pre_idx] = pre_val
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
            pretrained = torch.zeros(120, dtype=torch.float32)
            pretrained[pre_idx] = pre_val
            self.shifts = nn.Embedding.from_pretrained(
                pretrained.unsqueeze(1), freeze=freeze
            )
        else:
            pretrained = torch.zeros(120, dim, dtype=torch.float32)
            pretrained[pre_idx] = pre_val
            self.shifts = nn.Embedding.from_pretrained(pretrained, freeze=False)

class SolventwiseElementShift(nn.Module):
    """
    Performs solvent-wise element-wise shift to the outputs
    """
    
    def __init__(self, solvents=None, freeze=False):
        super().__init__()
        self.solvents = solvents
        self.solvents_idx = { solvent: i for i, solvent in enumerate(self.solvents) }
        solvent_shifts = []
        for i, solvent in enumerate(self.solvents):
            pretrained = torch.zeros(120, dtype=torch.float32)
            solvent_shifts.append(nn.Embedding.from_pretrained(
                pretrained.unsqueeze(1), freeze=freeze
            ))
        self.shifts = nn.ModuleList(solvent_shifts)

    def forward(self, elenums, solvent):
        """
        elenums: [num_nodes]
        solvent: [num_nodes]
        """
        shift = torch.zeros((elenums.shape[0], 1), dtype=torch.float32, device=elenums.device)
        for _, i in self.solvents_idx.items():
            solvent_mask = solvent == i
            shift[solvent_mask] = self.shifts[i](elenums[solvent_mask])
        return shift
    
    def load(self, solvent_idx, pre_idx, pre_val, freeze=False):
        pretrained = torch.zeros(120, dtype=torch.float32)
        pretrained[pre_idx] = pre_val
        self.shifts[solvent_idx] = nn.Embedding.from_pretrained(pretrained.unsqueeze(1), freeze=freeze)
    
    # def to(self, device):
    #     for _, shift in self.shifts.items():
    #         shift.to(device)
    #     return self

class ChargeShift(nn.Module):
    """
    Charge-wise shift, shifts are specific to each charge, with `torch.nn.Embedding`.
    Separated with ElementShift in case it changes (e.g. to a linear layer).
    
    To be deprecated.
    """
    
    def __init__(
        self,
        max_charge=10,
        pre_val=None,
        freeze=False,
    ):
        super().__init__()
        self.max_charge = max_charge
        pretrained = torch.zeros(2 * max_charge + 1, dtype=torch.float32)
        if pre_val is not None:
            pretrained = pre_val
        self.shifts = nn.Embedding.from_pretrained(pretrained.unsqueeze(1), freeze=freeze)
        
    def forward(self, charge):
        return self.shifts(charge.long() + self.max_charge)

    def load(
        self,
        max_charge,
        pre_val,
        freeze=False,
    ):
        pretrained = pre_val
        self.shifts = nn.Embedding.from_pretrained(pretrained.unsqueeze(1), freeze=freeze)

class LinearChargeShift(nn.Module):
    """
    Charge-wise shift, shifts are specific to each charge, with `torch.nn.Linear`.
    """
    
    def __init__(self, pre_val=torch.zeros(1), freeze=False):
        super().__init__()
        self.shifts = nn.Linear(1, 1, bias=False, dtype=torch.float32)
        self.load(pre_val, freeze)

    def forward(self, charge):
        return self.shifts(charge.unsqueeze(-1)).unsqueeze(-1)

    def load(self, pre_val, freeze=False):
        self.shifts.weight.data = pre_val.unsqueeze(0)
        self.shifts.weight.requires_grad = not freeze

class Normalizer(nn.Module):
    def __init__(self, mean, std, eps=torch.tensor(1e-5)):
        super().__init__()
        self.register_buffer("mean", mean.float())
        self.register_buffer("std", std.float())
        self.register_buffer("eps", eps.float())
        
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

class EnergyForceNormalizer(nn.Module):
    def __init__(self, energy_mean, energy_std, force_mean, force_std, eps=torch.tensor(1e-5)):
        super().__init__()
        self.register_buffer("energy_mean", energy_mean.float())
        self.register_buffer("energy_std", energy_std.float())
        self.register_buffer("force_mean", force_mean.float())
        self.register_buffer("force_std", force_std.float())
        self.register_buffer("eps", eps.float())
    
    # TODO: make sure this is correct
    def transform(self, x):
        x_energy, x_force = x
        energy_normalized = (x_energy - self.energy_mean) / (self.energy_std + self.eps)
        force_normalized = (x_force - self.force_mean) / (self.force_std + self.eps)
        return energy_normalized, force_normalized
    
    # TODO: make sure this is correct
    def inverse_transform(self, x):
        x_energy, x_force = x
        energy_unnormalized = x_energy * (self.energy_std + self.eps) + self.energy_mean
        force_unnormalized = x_force * (self.force_std + self.eps) + self.force_mean
        return energy_unnormalized, force_unnormalized