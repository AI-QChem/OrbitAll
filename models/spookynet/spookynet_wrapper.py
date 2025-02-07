import torch
import torch.nn as nn
from .spookynet import SpookyNet

class SpookyNetWrapper(nn.Module):
    def __init__(self, **kwargs):
        super(SpookyNetWrapper, self).__init__()
        self.model = SpookyNet(**kwargs).to(torch.float32)

    def forward(self, data):
        return self.model(
            data.z, # Z
            data.charge, # Q
            data.spin, # S
            data.pos, # R
            data.idx_i, # idx_i
            data.idx_j, # idx_j
            use_forces=False,
            use_dipole=False,
            num_batch=len(data.charge),
            batch_seg=data.batch_seg
        )[0]