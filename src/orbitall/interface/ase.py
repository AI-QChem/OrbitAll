from typing import Any, List, Optional
import os
import json
import torch
import torch.nn as nn

from ase.calculators.calculator import Calculator, all_changes
from ase.atoms import Atoms

from orbitall.interface.qmm_interface import QMMInterface
from orbitall.models.wrappers import OrbitAllWrapper
from orbitall.util.data import MolFeature
from orbitall.util.utilities import get_unit_conversion

from orbitall.models.orbitall.config import AOConfig
from orbitall.interface.gxtb import GxTBInterface
from orbitall.interface.gfn1xtb import GFN1xTBInterface

class OrbitAllCalculator(Calculator):
    """
    OrbitAll model wrapper.
    """
    implemented_properties = ["energy", "forces"]
    
    def __init__(
        self,
        model: OrbitAllWrapper,
        config_file: str = "config.json",
        base_method: str = "gxtb",
        atoms: Optional[Atoms] = None,
        mode: str = "default",
        solvation_model: str = None,
        device: str = "cpu",
        scratch_dir: str = "scratch",
        quiet_backend: bool = False,
        **kwargs
    ):
        Calculator.__init__(self, **kwargs)
        
        self._config = self._setup_config(config_file)
        self.base_method = base_method
        self.model = model
        self.mode = mode.lower()
        if solvation_model is not None:
            assert solvation_model.lower() == "gbe", "Only GBE solvation model is supported."
        self.solvation_model = solvation_model
        self.solvents_idx = None
        if solvation_model is not None:
            self.solvents_idx = model.elementwise_shift.solvents_idx
        if self.mode not in ["default", "md"]:
            raise ValueError(f"Invalid mode: {self.mode}. It should be 'default' or 'md'.")
        if base_method.lower() in ["gxtb", "g-xtb"]:
            from orbitall.models.orbitall.config import _build_gxtb_shells_map
            from orbitall.interface.gxtb import _DEFAULT_GXTB_PATH
            self._config.shells_map = _build_gxtb_shells_map()
            gxtb_kw = {
                k: kwargs[k]
                for k in ("gxtb_path", "use_xtbrun", "xtbrun_path")
                if k in kwargs
            }
            self.qmm_interface = GxTBInterface(
                config=self._config,
                scratch_dir=scratch_dir,
                mode=self.mode,
                device=device,
                quiet=quiet_backend,
                solvation_model=self.solvation_model,
                solvents_idx=self.solvents_idx,
                gxtb_path=gxtb_kw.get("gxtb_path", os.environ.get("GXTB_BIN_DIR", _DEFAULT_GXTB_PATH)),
                **{k: v for k, v in gxtb_kw.items() if k != "gxtb_path"},
            )
        elif base_method.lower() in ["gfn1-xtb", "gfn1", "xtb1"]:
            from orbitall.models.orbitall.config import _build_gfn1_shells_map
            self._config.shells_map = _build_gfn1_shells_map()
            self.qmm_interface = GFN1xTBInterface(
                config=self._config,
                device=device,
                verbosity=not quiet_backend,
            )
        else:
            raise ValueError(f"Invalid base method: {base_method}")
        self.atoms = atoms
        self.device = torch.device(device)
        if device != "cpu":
            self.to(self.device)
        
        self.energy_conversion = get_unit_conversion(self._config.output_unit, "eV")
        self.forces_conversion = get_unit_conversion(self._config.output_force_unit, "eV/angstrom")
        self.length_conversion = get_unit_conversion("bohr", "angstrom")
        
        self.model.eval()
        self.results = {}

    def is_cuda(self):
        return next(self.model.parameters()).is_cuda
    
    def to(self, device):
        self.model.to(device)
        self.qmm_interface.to(device)
        self.device = device
    
    def calculate(
        self,
        atoms: Atoms = None,
        properties: Optional[List[str]] = None,
        system_changes: List[str] = all_changes,
    ):
        if properties is None:
            properties = self.implemented_properties
        Calculator.calculate(self, atoms, system_changes)
        
        mol_feat = self.qmm_interface.calculate(
            atoms,
            self._config.two_body_features,
            get_energy=self.delta_learning_energy,
            get_forces=self.delta_learning_forces,
            edge_padding_size=self.edge_padding_size,
            max_neighbors=self.max_neighbors,
        )
        
        with torch.no_grad():
            energy, forces = self.model(mol_feat)
            energy = energy.double()
            forces = forces.double()
        
        if self.delta_learning_energy:
            energy += mol_feat.base_label
        if self.delta_learning_forces:
            forces += mol_feat.base_forces
        
        energy = energy * self.energy_conversion
        forces = forces * self.forces_conversion
        
        if self.is_cuda():
            energy = energy.cpu().item()
            forces = forces.cpu().numpy()
        else:
            energy = energy.item()
            forces = forces.numpy()
        
        self.results["energy"] = energy
        self.results["forces"] = forces
    
    def _setup_config(self, config_file: str):
        config = json.load(open(config_file))
        model_config = config["model"]
        data_config = config["data"]
        self.delta_learning_energy = config["delta_learning"]
        self.delta_learning_forces = config["delta_forces"] if "delta_forces" in config else False
        model_config.pop("name")
        out_config = AOConfig(**model_config)
        out_config.output_unit = data_config["output_unit"]
        out_config.output_force_unit = data_config["output_forces_unit"]
        out_config.max_neighbors = data_config["max_neighbors"]
        out_config.edge_padding_size = data_config["edge_padding_size"]
        self.edge_padding_size = out_config.edge_padding_size
        self.max_neighbors = out_config.max_neighbors
        return out_config
    
