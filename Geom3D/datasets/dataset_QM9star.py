import os
from itertools import repeat
import torch
import numpy as np
from scipy.constants import physical_constants
from torch_geometric.data import Data, InMemoryDataset


class MoleculeDatasetQM9Star(InMemoryDataset):
    def __init__(self, 
                 root, 
                 file_name,  
                 task,
                 rotation_transform=None,
                 transform=None, 
                 pre_transform=None, 
                 pre_filter=None):
        """
        A dataset class for QM9Star, based on the .pt file structure.
        """
        self.root = root
        self.file_name = file_name  # Save the specified .pt file name
        self.rotation_transform = rotation_transform
        self.transform = transform
        self.pre_transform = pre_transform
        self.pre_filter = pre_filter

        self.target_field = [
            "u0",
        ]

        self.hartree2ev = physical_constants["hartree-electron volt relationship"][0]
        self.conversion = {
            "u0": self.hartree2ev / 1000, # Convert from mili-Hartree to eV
        }

        self.task = task
        self.task_id =self.target_field.index(task)
        self.atom_dict = {"H": 1, "C": 6, "N": 7, "O": 8, "F": 9}

        
        super(MoleculeDatasetQM9Star, self).__init__(root, transform, pre_transform, pre_filter)

        self.data, self.slices = torch.load(self.processed_paths[0])
        print(f"Dataset loaded from {self.file_name}.pt with {len(self)} molecules.")

    def mean(self):
        y = torch.stack([self.get(i).y for i in range(len(self))], dim=0)
        return y.mean(dim=0)

    def std(self):
        y = torch.stack([self.get(i).y for i in range(len(self))], dim=0)
        return y.std(dim=0)
    
    def get(self, idx):
        data = Data()
        for key in self.data.keys():
            item, slices = self.data[key], self.slices[key]
            s = list(repeat(slice(None), item.dim()))
            s[data.__cat_dim__(key, item)] = slice(slices[idx], slices[idx + 1])
            data[key] = item[s]
        if self.rotation_transform is not None:
            data.positions = self.rotation_transform(data.positions)
        return data
    
    @property
    def raw_file_names(self):
        return [f"{self.file_name}.pt"]

    @property
    def processed_file_names(self):
        return f"processed_{self.file_name}.pt"


    def process(self):
        """
        Process the raw .pt file into PyTorch Geometric Data objects and save them as slices.
        Includes linear fit for atomic contributions and energy correction.
        """
        raw_path = self.raw_paths[0]

        # Load the raw dataset
        raw_data = torch.load(raw_path, weights_only=False)

        # Collect data for linear fit
        atom_counts = []
        energy_values = []

        for feature in raw_data.features:
            # Count the number of each type of atom
            counts = [0] * len(self.atom_dict)
            for atomic_number in feature.atomic_numbers:
                if atomic_number in self.atom_dict.values():
                    idx = list(self.atom_dict.values()).index(atomic_number)
                    counts[idx] += 1
            atom_counts.append(counts)
            energy_values.append(feature.label)

        # Perform linear fit
        atom_counts = np.array(atom_counts, dtype=np.float64)  # Ensure 2D array [num_molecules, num_atom_types]
        energy_values = np.array(energy_values, dtype=np.float64).flatten()  # Ensure 1D array [num_molecules]
        coeffs, _, _, _ = np.linalg.lstsq(atom_counts, energy_values[:, np.newaxis], rcond=None)
        coeffs = coeffs.flatten()  # Flatten to 1D for further use
        print(f"Linear fit coefficients (atomic contributions): {coeffs}")

        # Process each molecule into Data objects
        data_list = []
        for i, feature in enumerate(raw_data.features):
            data = Data()
            # Atomic numbers (converted to 0-indexed)
            data.x = torch.tensor(np.array([n - 1 for n in feature.atomic_numbers]), dtype=torch.long)
            data.positions = torch.tensor(feature.geometry, dtype=torch.float)
            data.positions /= (physical_constants["Bohr radius"][0] * 1e10)
            data.id = torch.tensor([i])

            # Spin and charge
            data.charge = torch.tensor([feature.charge.flatten()], dtype=torch.float)
            mult = feature.id["Mult"]
            if mult == 'singlet':
                data.spin = torch.tensor([0], dtype=torch.float)
            elif mult == 'doublet':
                data.spin = torch.tensor([1], dtype=torch.float)
            else:
                raise ValueError(f"Unsupported spin multiplicity: {mult}")
            

            # TESTING:
            data.x = torch.stack([data.x, data.x, data.x], dim=1) # shape [nat, 3]

            # Energy & correction
            counts = [0] * len(self.atom_dict)
            for atomic_number in feature.atomic_numbers:
                if atomic_number in self.atom_dict.values():
                    idx = list(self.atom_dict.values()).index(atomic_number)
                    counts[idx] += 1
            correction = np.dot(counts, coeffs)
            corrected_energy = feature.label - correction

            data.y = torch.tensor([corrected_energy], dtype=torch.float) * self.conversion[self.task]

            data_list.append(data)

        if self.pre_filter is not None:
            data_list = [data for data in data_list if self.pre_filter(data)]
        
        if self.pre_transform is not None:
            data_list = [self.pre_transform(data) for data in data_list]

        data, slices = self.collate(data_list)
        torch.save((data, slices), self.processed_paths[0])
        print(f"Processed {len(data_list)} molecules and saved to {self.processed_paths[0]}.")


    # def process(self):
    #     """
    #     Process the raw .pt file into PyTorch Geometric Data objects and save them as slices.
    #     """
    #     raw_path = self.raw_paths[0]

    #     # Load the raw dataset
    #     raw_data = torch.load(raw_path, weights_only=False)

    #     data_list = []
    #     for i, feature in enumerate(raw_data.features):
    #         data = Data()
    #         data.x = torch.tensor(np.array([n-1 for n in feature.atomic_numbers]), dtype=torch.long)
    #         # Convention of Geom3D: 0-indexed atomic numbers
    #         data.positions = torch.tensor(feature.geometry, dtype=torch.float) # Bohr from qcm_ml convention
    #         data.positions /= (physical_constants["Bohr radius"][0] * 1e10)
    #         data.id = torch.tensor([i])
    #         # data.id = torch.tensor([feature.id], dtype=torch.long)
    #         # data.charge = torch.tensor([feature.charge], dtype=torch.float)
    #         data.y = torch.tensor([feature.label], dtype=torch.float) * self.conversion[self.task]

    #         data_list.append(data)

    #     if self.pre_filter is not None:
    #         data_list = [data for data in data_list if self.pre_filter(data)]
        
    #     if self.pre_transform is not None:
    #         data_list = [self.pre_transform(data) for data in data_list]

    #     # Save processed data as PyTorch Geometric format
    #     data, slices = self.collate(data_list)
    #     torch.save((data, slices), self.processed_paths[0])
        

    