import pytest
import torch
from util.data import SpookyNetDataset
from torch_geometric.nn import radius_graph

@pytest.mark.filterwarnings("ignore::DeprecationWarning", "ignore::FutureWarning", "ignore::UserWarning")
def test_train_model(model_fixture):
    """
    Test training step using a dummy batch.
    """
    model, model_name = model_fixture
    
    class DummyBatch:
        def __init__(self, cutoff=1):
            self.num_molecules = torch.randint(2, 5, (1,)).item()  # Random number of molecules
            self.natoms_per_mol = torch.randint(3, 10, (self.num_molecules,))
            self.batch_size = self.natoms_per_mol.sum().item()
            
            self.z = torch.tensor([1, 6, 7, 8, 9])[torch.randint(0, 5, (self.batch_size,))]
            self.pos = torch.rand(self.batch_size, 3, dtype=torch.float32)
            self.charge = torch.randint(-1, 1, (self.num_molecules,), dtype=torch.float32)
            self.spin = torch.randint(0, 2, (self.num_molecules,), dtype=torch.float32)
            self.natoms = self.natoms_per_mol
            self.batch = torch.cat([torch.full((n,), i, dtype=torch.long) for i, n in enumerate(self.natoms_per_mol)])
            self.batch_seg = self.batch.clone()  # Needed for SpookyNet
            self.get_label = lambda delta_learning: torch.rand(self.num_molecules, 1, dtype=torch.float32)
            
            self.edge_index = self._batch_radius_graph(cutoff)
            self.radius_edge_index = self.edge_index
            self.idx_i, self.idx_j = self._batch_neighborlists()

        def _batch_neighborlists(self):
            idx_i_list = []
            idx_j_list = []
            offset = 0
            
            for nat in self.natoms_per_mol:
                idx_i, idx_j = SpookyNetDataset._get_neighborlists(nat.item())
                idx_i_list.append(idx_i + offset)
                idx_j_list.append(idx_j + offset)
                offset += nat.item()

            return torch.cat(idx_i_list, dim=0), torch.cat(idx_j_list, dim=0)
        
        def _batch_radius_graph(self, cutoff):
            edge_list, offset = [], 0
            for nat in self.natoms_per_mol:
                nat_val = int(nat)
                pos_mol = self.pos[offset:offset+nat_val]
                ei = radius_graph(pos_mol, r=cutoff, loop=False)
                if ei.numel() > 0:
                    edge_list.append(ei + offset)
                offset += nat_val
                return torch.cat(edge_list, dim=1)

        def to(self, device):
            for attr in vars(self):
                if isinstance(getattr(self, attr), torch.Tensor):
                    setattr(self, attr, getattr(self, attr).to(device))
            return self
        
        def detach(self):
            for attr in vars(self):
                if isinstance(getattr(self, attr), torch.Tensor):
                    setattr(self, attr, getattr(self, attr).detach())

    batch = DummyBatch().to("cpu")
    
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-5)
    criterion = torch.nn.L1Loss()
    
    model.train()
    optimizer.zero_grad()
    
    if model_name == "orbspin": # OrbSpin test expects a failure due to missing `lr_vl`
        with pytest.raises(AttributeError, match=".*lr_vl.*"):
            output = model(batch)
    else:
        output = model(batch)

        print("output", output)

        label = batch.get_label(False)

        assert output.shape == label.shape, f"Output shape {output.shape} does not match label shape {label.shape}"
        loss = criterion(output, label)
        loss.backward()
        optimizer.step()

        assert loss.item() >= 0, f"Unexpected loss value: {loss.item()}"
