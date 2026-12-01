from ase.atoms import Atoms
from typing import List
import torch
import shutil
from orbitall.interface.qmm_interface import QMMInterface
from orbitall.models.orbitall.models.o3 import GxTBGraphLoader
from orbitall.models.orbitall.config import AOConfig, _build_gxtb_shells_map
from orbitall.util.constants import SYMBOLS
import os
from pathlib import Path
import numpy as np
import subprocess
from orbitall.interface.molden_parser import MoldenParser
from orbitall.util.utilities import get_unit_conversion
from orbitall.util.data import MolFeature

_XTBRUN_SCRIPT = Path(__file__).resolve().parent / "xtbrun"

# GXTB_BIN_DIR env var or the vendored binary under third_party/.
_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_GXTB_PATH = os.environ.get(
    "GXTB_BIN_DIR",
    str(_REPO_ROOT / "third_party" / "g-xtb" / "xtb-6.7.1" / "bin"),
)


def _read_text(path: str | Path) -> str:
    return Path(path).read_text()

def _find_line_index(lines: list[str], needle: str) -> int:
    for i, line in enumerate(lines):
        if needle.lower() in line.lower():
            return i
    raise ValueError(f"Could not find section containing: {needle!r}")

class GxTBInterface(QMMInterface):
    """
    Interface for GxTB calculations.
    """
    
    def __init__(
        self,
        config: AOConfig,
        scratch_dir: str = ".",
        mode: str = "default",
        device: str = "cpu",
        quiet: bool = False,
        gxtb_path: str = _DEFAULT_GXTB_PATH,
        use_xtbrun: bool = True,
        xtbrun_path: str | Path | None = None,
        solvation_model: str = None,
        solvents_idx: dict = None,
    ):
        super().__init__()
        os.makedirs(scratch_dir, exist_ok=True)
        os.environ["PATH"] =  f"{gxtb_path}:" + os.environ["PATH"]
        
        self.molden_parser = MoldenParser()
        self.graphgen = GxTBGraphLoader(config, load_onebody=False)
        self.scratch_dir = scratch_dir
        self.mode = mode.lower()
        self.device = torch.device(device)
        self.MOLNAME = "_mol"
        self.quiet = quiet
        self.use_xtbrun = use_xtbrun
        self._xtbrun_path = Path(xtbrun_path) if xtbrun_path is not None else _XTBRUN_SCRIPT
        self.solvation_model = solvation_model
        self.solvents_idx = solvents_idx
        
        assert solvation_model is None or solvation_model.lower() in ["gbe"], "Only GBE solvation model is currently supported."
        
        self.energy_coeff = get_unit_conversion("hartree", config.output_unit)
        self.forces_coeff = get_unit_conversion("hartree/bohr", config.output_force_unit)
        if device != "cpu":
            self.graphgen.to(self.device)
        
    def _scf(
        self,
        numbers,
        positions,
        charge=0,
        uhf=0,
        e_field=None,
        epsilon_r=None,
        solvent=None,
        solvation_model=None,
        get_energy=None,
        get_forces=None,
    ) -> dict:
        """
        Calculate the energy of the atoms.
        """
        if epsilon_r is not None and solvent is not None:
            raise ValueError("epsilon_r and solvent cannot be both provided")
        if solvation_model is None:
            solvation_model = self.solvation_model
        
        self._execute_gxtb(
            numbers, positions, charge, uhf,
            epsilon_r=epsilon_r,
            solvent=solvent,
            solvation_model=solvation_model,
            e_field=e_field,
            get_energy=get_energy,
            get_forces=get_forces,
        )
        res = self._parse_gxtb_output(get_energy=get_energy, get_forces=get_forces)
        return res        
        
    def calculate(
        self,
        atoms: Atoms,
        two_body_features: List[str],
        get_energy: bool = False,
        get_forces: bool = False,
        edge_padding_size: int = 64,
        max_neighbors: int = 64,
    ) -> dict:
        mult = atoms.info.get("spin", None) or 1
        mult = mult or 1
        charge = atoms.info.get("charge", 0)
        epsilon_r = atoms.info.get("epsilon_r", None) # implicit solvation dielectric constant
        solvent = atoms.info.get("solvent", "vacuum")
        if solvent != "vacuum" and self.solvents_idx is None:
            raise ValueError("solvents_idx must be provided for implicit solvation")
        numbers = atoms.get_atomic_numbers()
        positions = atoms.get_positions()
        symbols = atoms.get_chemical_symbols()
        spin = mult - 1
        # e_field = atoms.info.get("e_field", None)
        e_field = None
        
        solvation_model = getattr(self, "solvation_model", None)
        scf_result = self._scf(
            numbers=numbers,
            positions=positions,
            charge=charge,
            uhf=spin,
            epsilon_r=epsilon_r,
            e_field=e_field,
            solvent=solvent,
            solvation_model=solvation_model,
            get_energy=get_energy,
            get_forces=get_forces,
        )
        
        if self.solvents_idx is not None and solvent not in self.solvents_idx:
            # print("WARNING: solvent not in solvents_idx:", solvent)
            # print("Continuing with vacuum solvent")
            solvent = "vacuum"
        
        molfeat = MolFeature(
            z=torch.from_numpy(numbers),
            pos=torch.from_numpy(positions),
            charge=torch.tensor(charge).unsqueeze(0),
            spin=torch.tensor(spin).unsqueeze(0),
            solvent=torch.tensor([self.solvents_idx[solvent]] * len(numbers)) if self.solvents_idx is not None else None,
            base_label=torch.tensor(scf_result["energy"], dtype=torch.float64).unsqueeze(0) if get_energy else None,
            base_forces=torch.tensor(scf_result["forces"], dtype=torch.float64) if get_forces else None,
            symbols=symbols,
            feat_2body=torch.stack(
                [
                    torch.from_numpy(scf_result[M])
                    for M in two_body_features
                ],
                dim=-1,
            ),
            **scf_result["additional_info"],
        )
        
        if self.is_cuda():
            molfeat.to(self.device)
        
        self.graphgen(
            molfeat,
            low_memory=True,
            padding_size=edge_padding_size,
            max_neighbors=max_neighbors,
        )
        del molfeat.feat_2body
        del molfeat.symbols
        for key in scf_result["additional_info"]:
            delattr(molfeat, key)
        
        return molfeat
    
    def _execute_gxtb(
        self,
        numbers,
        positions,
        charge,
        uhf,
        epsilon_r=None,
        solvent=None,
        solvation_model=None,
        e_field=None,
        get_energy=None,
        get_forces=None,
    ):
        symbols = [SYMBOLS[n] for n in numbers]
        xyz_name = f"{self.MOLNAME}.xyz"
        xyz_path = os.path.join(self.scratch_dir, xyz_name)
        with open(xyz_path, "w") as f:
            f.write(f"{len(numbers)}\n\n")
            for i in range(len(numbers)):
                f.write(f"{symbols[i]} {positions[i][0]} {positions[i][1]} {positions[i][2]}\n")
        
        try:
            if self.mode == "default":
                xtbrestart = os.path.join(self.scratch_dir, "xtbrestart")
                os.remove(xtbrestart) if os.path.exists(xtbrestart) else None
            engrad = os.path.join(self.scratch_dir, f"{self.MOLNAME}.engrad")
            os.remove(engrad) if os.path.exists(engrad) else None
            
            command = [xyz_name, "--gxtb", "--chrg", str(charge), "--uhf", str(uhf)]
            if solvent != "vacuum" and solvation_model in ["alpb", "gbsa", "gbe", "cosmo"]:
                command.extend([f"--{solvation_model}", solvent])
            # TODO: Future, add solvation methods based on epsilon_r
            command.extend(["--grad", "--molden"])
            
            if self.use_xtbrun:
                if not self._xtbrun_path.is_file():
                    raise FileNotFoundError(
                        f"use_xtbrun=True but xtbrun script not found: {self._xtbrun_path}"
                    )
                runner: list[str] = ["/bin/bash", str(self._xtbrun_path)]
            else:
                runner = ["xtb"]

            subprocess.run(
                runner + command,
                cwd=self.scratch_dir,
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
        except subprocess.CalledProcessError as e:
            print(f"gxtb failed with return code {e.returncode}")
            print(e.stdout)
            raise
    
    def _parse_gxtb_output(self, get_energy=True, get_forces=True):
        molden_file = os.path.join(self.scratch_dir, "molden.input")
        res, mol = self.molden_parser(molden_file)
        gxtb_res = self._parse_xtb_engrad(os.path.join(self.scratch_dir, f"{self.MOLNAME}.engrad"))
        gxtb_energy = gxtb_res["energy"]
        gxtb_forces = -gxtb_res["gradients"]
        contr_coeffs = self._get_contr_coeffs(mol)
        res["H_Z"] = res["H"] / sum(mol.atom_charges())
        del res["H"]
        if get_energy:
            res["energy"] = gxtb_energy * self.energy_coeff
        if get_forces:
            res["forces"] = gxtb_forces * self.forces_coeff
        etemp_path = os.path.join(self.scratch_dir, f"{self.MOLNAME}.SCF_ETEMP")
        scf_etemp = None
        if os.path.isfile(etemp_path):
            scf_etemp = Path(etemp_path).read_text().strip() or None

        res["additional_info"] = {
            "contr_coeffs": contr_coeffs,
            "scf_etemp": scf_etemp,
        }
        return res
    
    def _parse_xtb_engrad(self, path: str) -> dict:
        """
        xtb/orca-style `.engrad` (comment lines + blocks).

        Returns keys: energy_hartree, gradients (N,3), coordinates (N,3) in bohr,
        atomic_numbers, symbols, gradient_unit, coordinates_unit.
        """
        text = _read_text(path)
        lines = text.splitlines()

        n_atoms_idx = _find_line_index(lines, "Number of atoms")
        energy_idx = _find_line_index(lines, "current total energy in Eh")
        grad_idx = _find_line_index(lines, "current gradient in Eh/bohr")
        
        n_atoms = None
        for i in range(n_atoms_idx + 1, len(lines)):
            s = lines[i].strip()
            if s and not s.startswith("#"):
                n_atoms = int(s)
                break
        if n_atoms is None:
            raise ValueError("Could not parse number of atoms")

        energy = None
        for i in range(energy_idx + 1, len(lines)):
            s = lines[i].strip()
            if s and not s.startswith("#"):
                energy = float(s)
                break
        if energy is None:
            raise ValueError("Could not parse total energy")

        grad_values: list[float] = []
        i = grad_idx + 1
        while i < len(lines) and len(grad_values) < 3 * n_atoms:
            s = lines[i].strip()
            if s and not s.startswith("#"):
                grad_values.append(float(s))
            i += 1

        if len(grad_values) != 3 * n_atoms:
            raise ValueError(f"Expected {3 * n_atoms} gradient values, found {len(grad_values)}")

        gradients = np.array(grad_values, dtype=float).reshape(n_atoms, 3)

        return {
            "energy": energy, # in Hartree
            "gradients": gradients, # in Eh/bohr
        }
    
    def _get_contr_coeffs(self, mol, syms=None):
        if syms is None:
            syms = [SYMBOLS[z] for z in mol.atom_charges()]
        keys = [f"{sym}{i+1}" for i, sym in enumerate(syms)]
        bases = mol._basis
        contr_coeffs = []
        for key in keys:
            contr_coeffs_atom = []
            for l, *params in bases[key]:
                contr_coeff_l = [param[1] for param in params]
                contr_coeffs_atom.extend(contr_coeff_l * (2*l+1))
            contr_coeffs.append(torch.tensor(contr_coeffs_atom))
        return contr_coeffs