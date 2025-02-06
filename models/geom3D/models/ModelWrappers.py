import torch.nn as nn

class DimeNetPlusPlusWrapper(nn.Module):
    def __init__(self, **kwargs):
        from .DimeNetPlusPlus import DimeNetPlusPlus
        super(DimeNetPlusPlusWrapper, self).__init__()
        self.model = DimeNetPlusPlus(**kwargs)

    def forward(self, data):
        return self.model(
            data.z,
            data.pos,
            data.batch,
            Q=data.charge,
            S=data.spin,
            # edge_index=data.edge_index,
        )
        
class SchNetWrapper(nn.Module):
    def __init__(self, **kwargs):
        from .SchNet import SchNet
        super(SchNetWrapper, self).__init__()
        self.model = SchNet(**kwargs)

    def forward(self, data):
        return self.model(
            data.z,
            data.pos,
            batch=data.batch,
            Q=data.charge,
            S=data.spin,
        )

class PaiNNWrapper(nn.Module):
    def __init__(self, **kwargs):
        from .PaiNN import PaiNN
        super(PaiNNWrapper, self).__init__()
        self.model = PaiNN(**kwargs)

    def forward(self, data):
        return self.model(
            data.z,
            data.pos,
            data.radius_edge_index,
            data.batch,
            Q=data.charge,
            S=data.spin
        )
