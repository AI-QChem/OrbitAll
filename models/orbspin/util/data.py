from dataclasses import dataclass
from typing import List
import warnings
import os
from pathlib import Path
from tqdm import tqdm

import torch
import h5py
import numpy as np
from torch.utils.data import Dataset, DataLoader
from torch_gauge.verlet_list import VerletList

import qcm_ml.orbnet_equi.models as models
from qcm_ml.orbnet_equi.config import AOConfig
from qcm_ml.orbnet_equi.util.utilities import get_unit_conversion

atomic_number_to_symbol_dict = {
    1: "H",
    6: "C",
    7: "N",
    8: "O",
    9: "F",
}


@dataclass
class Molecule:
    def __init__(self, atomic_numbers, geometry, charge=0, mag_mom=0):
        self.atomic_numbers = atomic_numbers
        self.geometry = geometry
        self.charge = charge
        self.symbols = [
            atomic_number_to_symbol_dict[atm] for atm in self.atomic_numbers
        ]
        self.mag_mom = mag_mom


class MolFeature:
    """
    Bagged matrices (T[\Psi]) and atomic metadata
    """

    def __init__(
        self,
        identifier,
        feat_2body=None,
        feat_1body=None,
        molecule=None,
        lr_vl=None,
        sr_vl=None,
        label=None,
        label_force=None,
        feat_grads=None,
        multitask=False,
    ):
        self.id = identifier
        self.feat_2body = feat_2body
        self.lr_vl = lr_vl
        self.sr_vl = sr_vl
        self.feat_1body = feat_1body
        self.label = label
        self.molecule: Molecule = molecule
        self.geometry = None
        self.label_force = label_force
        self.feat_grads = feat_grads
        self.multitask = multitask
        if self.molecule is not None:
            self.geometry = torch.from_numpy(self.molecule.geometry)
            self.charge = torch.DoubleTensor([[self.molecule.charge]])
            self.atomic_numbers = torch.from_numpy(self.molecule.atomic_numbers)
        if self.label_force is not None:
            if self.geometry is not None:
                self.geometry.requires_grad = True
            if self.feat_2body is not None:
                self.feat_2body.requires_grad = True
        self.device = "cpu"

    def get_label(self, task_name=None):
        if self.multitask:
            if task_name is None:
                raise ValueError("task_name is required for multitask")
            return self.label[task_name]
        elif self.label_force is not None:
            return self.label, self.label_force
        else:
            return self.label

    def to(self, device):
        
        if self.multitask:
            label = {task_name: self.label[task_name].to(device) for task_name in self.label.keys()}
        else:
            label = self.label.to(device)
        
        dev_f = MolFeature(
            self.id,
            lr_vl=self.lr_vl.to(device) if self.lr_vl else None,
            sr_vl=self.sr_vl.to(device) if self.sr_vl else None,
            label=label,
            label_force=(
                self.label_force.to(device) if self.label_force is not None else None
            ),
            feat_grads=(
                self.feat_grads.to(device, non_blocking=True)
                if self.feat_grads is not None
                else None
            ),
            multitask=self.multitask,
        )
        dev_f.molecule = self.molecule
        if self.feat_2body is not None:
            dev_f.feat_2body = self.feat_2body.to(device)
        if self.geometry is not None:
            dev_f.geometry = self.geometry.to(device)
            dev_f.atomic_numbers = self.atomic_numbers.to(device)
        if self.charge is not None:
            dev_f.charge = self.charge.to(device)
        dev_f.device = device
        return dev_f

    @staticmethod
    def batch(features: List["MolFeature"]):
        # The label is in general a vector or spherical tensor which can be of variable length.
        # Need to make the singleton dimension beforehand for scalar labels

        if features[0].multitask:
            label = {}
            for task_name in features[0].label.keys():
                label[task_name] = torch.cat([f.label[task_name] for f in features], dim=0)
        else:
            label = torch.cat([f.label for f in features], dim=0)
        
        batchedfeat = MolFeature(
            [f.id for f in features],
            lr_vl=VerletList.batch([f.lr_vl for f in features]),
            label=label,
            multitask=features[0].multitask,
        )
        if features[0].label_force is not None:
            batchedfeat.molecule = [f.molecule for f in features]
            batchedfeat.geometry = torch.stack([f.geometry for f in features], dim=0)
            batchedfeat.atomic_numbers = torch.stack(
                [f.atomic_numbers for f in features],
                dim=0,
            )
            batchedfeat.feat_2body = torch.stack(
                [f.feat_2body for f in features], dim=0
            )
            batchedfeat.label_force = torch.stack(
                [f.label_force for f in features], dim=0
            )
            batchedfeat.feat_grads = torch.stack(
                [f.feat_grads for f in features], dim=0
            )
        batchedfeat.charge = torch.cat([f.charge for f in features], dim=0)
        batchedfeat.batched = True
        return batchedfeat


class BasicDataset(Dataset):
    def __init__(self, features, name="train"):
        self.features = features
        self.name = name

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx]

    def batcher(self, batch):
        features = batch
        batch_feature_sets = MolFeature.batch(features)
        return batch_feature_sets


class MolDataset(BasicDataset):
    """
    Molecular Dataset

    """

    def __init__(
        self,
        config: AOConfig,
        mode: str = "train",
        name=None,
        metadata_only=False,
        hide_tqdm=False,
    ):
        self.config = config
        if self.config.forces:
            self.graphgen = models.o3.MiniDenseLoader()
        else:
            self.graphgen = models.o3.GraphLoader(config, load_onebody=False)

        self.mode = mode
        self.name = name
        self.metadata_only = metadata_only
        self.hide_tqdm = hide_tqdm
        if name is not None:
            self.name = name
        else:
            dataset_names = [Path(p).stem for p in self.config.datafile]
            self.name = (
                "_".join(dataset_names) if len(dataset_names) > 1 else dataset_names[-1]
            )

        self.features = []
        self._process()
        
        return None

    def _process(self):
        """
        Process the data

        Return: None
        """

        self.features = []

        if self.mode == "test":
            max_mol = self.config.max_test_mol
            mults = self.config.test_mults
        elif self.mode == "val":
            max_mol = self.config.max_val_mol
            mults = self.config.val_mults
        else:
            max_mol = self.config.max_mol
            mults = self.config.train_mults

        files = []
        for data_path in self.config.datafile:
            file_extension = Path(data_path).suffix
            if file_extension == ".hdf5":
                files.append(h5py.File(data_path, "r"))
            else:
                raise ValueError(
                    f"Unknown file extension: {file_extension}. Supported extension is .hdf5"
                )

        if self.config.openshell:
            mult_map = {
                0: "singlet",
                1: "doublet",
                2: "triplet",
                3: "quartet",
                4: "quintet",
            }

        np.random.seed(self.config.seed)
        if self.config.shuffle_geoms:
            samples = []
            for i, file in enumerate(files):
                if self.mode in file.keys():
                    mol_ids = file[self.mode].keys()
                    for mol in mol_ids:
                        geo_ids = file[self.mode][mol].keys()
                        for geo in geo_ids:
                            if self.config.openshell is False:
                                samples.append((i, mol, geo))
                            elif mults is None:
                                samples.append((i, mol, geo))
                            else:
                                net_spin = file[self.mode][mol][geo]["net_spin"][()]
                                if mult_map[net_spin] in mults:
                                    samples.append((i, mol, geo))
            np.random.shuffle(samples)
            samples = samples[:max_mol]
        else:
            print("Not Shuffling Geoms")
            mol_samples = []
            if mults is None:
                eg_mol = list(files[0][self.mode].keys())[0]
                mults = []
                for geo in files[0][self.mode][eg_mol].keys():
                    net_spin = files[0][self.mode][eg_mol][geo]["net_spin"][()]
                    mults += [mult_map[net_spin]]
            for i, file in enumerate(files):
                if self.mode in file.keys():
                    mol_ids = file[self.mode].keys()
                    for mol in mol_ids:
                        mol_samples.append((i, mol))
            np.random.shuffle(mol_samples)
            mol_samples = mol_samples[:(max_mol // len(mults))]
            samples = []
            for i, mol in mol_samples:
                for geo in files[i][self.mode][mol].keys():
                    samples.append((i, mol, geo))
        
        if not self.hide_tqdm:
            samples = tqdm(samples)
        for i, mol, geo in samples:
            features = files[i][self.mode][mol][geo]
            multiplicity = None
            if self.config.openshell:
                net_spin = features["net_spin"][()]
                multiplicity = mult_map[net_spin]
            identifier = {"MolID": mol, "GeoID": geo, "Mult": multiplicity}

            try:
                mol_feature = self._extract_from_h5data(identifier, features)
                self.features.append(mol_feature)
            except KeyError as e:
                print(e)
                # raise f"Bad Geometry. mol: {mol}, geo: {geo}, mult: {multiplicity}"

        for file in files:
            file.close()

        return None

    def _extract_from_h5data(self, identifier, features):
        """
        Get MolFeature from the given h5 type data.

        Return: MolFeature
        """
        feat_2body = torch.stack(
            [
                torch.from_numpy(
                    features[f"2body/{feat}"][()].copy(),
                )
                for feat in self.config.two_body_features
            ],
            dim=-1,
        )
        molecule = Molecule(
            atomic_numbers=features["atomic_numbers"][()],
            geometry=features["geometry_bohr"][()],
            charge=features["charge"][()] if "charge" in features else 0,
            mag_mom=features["net_spin"][()] if "net_spin" in features else 0,
        )

        label_force = None
        feat_grads = None
        if self.config.forces:
            label_force = torch.from_numpy(
                features[self.config.force_label][()] * self.config.force_coeff
            )
            feat_grads = torch.stack(
                [
                    torch.from_numpy(
                        features[f"2body_grad/{feat}"][()],
                    )
                    for feat in self.config.two_body_features
                ],
                dim=-1,
            )
            feat_grads = feat_grads.permute(2, 3, 0, 1, 4)

        mol_feature = MolFeature(
            identifier,
            feat_2body=feat_2body,
            feat_1body=None,
            molecule=molecule,
            lr_vl=None,
            sr_vl=None,
            label=None,
            label_force=label_force,
            feat_grads=feat_grads,
            multitask=self.config.multitask,
        )

        if self.config.orbital_features:
            mol_feature.orbitals = torch.DoubleTensor(
                features[self.config.feat_orbitals_name][()]
            )
            mol_feature.occs = torch.DoubleTensor(
                features[self.config.feat_occs_name][()]
            )
            mol_feature.eorbs = torch.DoubleTensor(
                features[self.config.feat_eorbs_name][()]
            )
            mol_feature.lumo = features[self.config.feat_lumo_name][()]
            mol_feature.homo = features[self.config.feat_homo_name][()]
            mol_feature.fermi = features[self.config.feat_fermi_name][()]
            if not self.config.openshell:
                mol_feature.lumo = mol_feature.lumo[0]
                mol_feature.homo = mol_feature.homo[0]
                mol_feature.fermi = mol_feature.fermi[0]

        if self.config.multitask:
            label = {}
            for task in self.config.tasks:
                label_raw = features[task["label"]][()].copy()
                if isinstance(label_raw, np.float64):
                    label_raw = np.asarray([[label_raw]])
                elif label_raw.ndim == 1:
                    label_raw = np.asarray([label_raw])
                label_coeff = get_unit_conversion(task["label_unit"], task["output_unit"])
                label[task["task_name"]] = torch.from_numpy(
                    label_coeff * label_raw
                )
        else:
            label_raw = features[self.config.label][()].copy()
            if isinstance(label_raw, np.float64):
                label_raw = np.asarray([[label_raw]])
            elif label_raw.ndim == 1:
                label_raw = np.asarray([label_raw])
            label = torch.from_numpy(self.config.label_coeff * label_raw)
        mol_feature.label = label

        try:
            self.graphgen(mol_feature, low_memory=False)
        except RuntimeError:
            mol = identifier["MolID"]
            geo = identifier["GeoID"]
            mult = identifier["Mult"]
            raise f"Failed to load graph. mol: {mol}, geo: {geo}, mult: {mult}"

        return mol_feature
    
    def get_subset(self, filter_fn, name=""):
        features = [f for f in self.features if filter_fn(f)]
        name = f"{self.mode}_{name}"
        return BasicDataset(features, name=name)

    def get_multiplicity_subset(self, multiplicity):
        assert self.config.openshell is True
        features = [f for f in self.features if f.id["Mult"] == multiplicity]
        name = f"{self.mode}_{multiplicity}"
        return BasicDataset(features, name=name)
