try:
    from tblite.interface import Calculator
    _TBLITE_AVAILABLE = True
except ImportError:
    Calculator = None  # type: ignore[misc, assignment]
    _TBLITE_AVAILABLE = False
    print("tblite is not installed. If you want to use GFN1-xTB baseline, please install it.")

from ase.atoms import Atoms
from typing import List
import torch
import os

from orbitall.interface.qmm_interface import QMMInterface
from orbitall.models.orbitall.models.o3 import GraphLoader
from orbitall.models.orbitall.config import AOConfig
from orbitall.util.utilities import get_unit_conversion
from orbitall.util.data import MolFeature

import numpy as np
import numpy.linalg as LA
from pymatgen.core.periodic_table import Element

elements_atomnumber_dict = {element.symbol: element.Z for element in Element}

def _get_perm_map(element_numbers):
    """
    Permutation map for converting the matrices obtained from `tblite`
    GFN-xTB (closed shell) to the convention for qcore.

    Input (tblite) convention:
     - H: [1s, 2s]
     - C,N,O,F: [2s, 2py, 2pz, 2px]
    Output (qcore) convention:
     - H: [1s, 2s] (no change)
     - C,N,O,F: [2s, 2px, 2pz, 2py]
    """
    n_so = 0
    for el in element_numbers:
        if el == 1:
            n_so += 2
        else:
            n_so += 4

    perm_map = np.zeros(n_so, dtype=int)
    idx = 0
    for el in element_numbers:
        if el == 1:
            pmap = [idx, idx + 1]
            perm_map[idx : idx + 2] = pmap
            idx += 2
        else:
            # [s, py, pz, px] -> [s, px, pz, py]
            pmap = [idx, idx + 3, idx + 2, idx + 1]
            perm_map[idx : idx + 4] = pmap
            idx += 4
    return perm_map


def apply_perm_map(mat, perm_map):
    ndim = mat.ndim
    if ndim == 1:
        matp = mat[perm_map]
    elif ndim == 2:
        matp = mat[perm_map, :]
        matp = matp[:, perm_map]
    else:
        raise ValueError("Only 1D and 2D arrays are supported.")
    return matp


def read_xyz(xyzfile_path):
    n_atoms = np.loadtxt(xyzfile_path, max_rows=1, dtype=int)[()]
    atom_symbols = np.loadtxt(
        xyzfile_path, skiprows=2, usecols=[0], max_rows=n_atoms, dtype=str
    ).reshape((n_atoms,))
    element_numbers = np.array(
        [elements_atomnumber_dict[symbol] for symbol in atom_symbols]
    )

    coordinates = (
        np.loadtxt(
            xyzfile_path, skiprows=2, usecols=[1, 2, 3], max_rows=n_atoms
        ).reshape((n_atoms, 3))
        * 1.8897259886 # angstrom to bohr
    )

    return element_numbers, coordinates

def generate_xtb_features(
    element_numbers,
    coordinates,
    option="GFN1-xTB",
    charge=None,
    uhf=None,
    cpcm_epsilon=None, # for CPCM
    electronic_temperature=None,
    cutoff=None,
    spin_pol=False,
    get_energy=False,
    get_forces=False,
    get_dipole=False,
    get_partial_charges=False,
    # density_kernel=False,
    verbosity=False,
    **kwargs
):
    """
    Generates Fock matrix (F), density matrix (P), overlap matrix (S),
    and core Hamiltonian matrix (H) using the `tblite` library.

    Input:
    - element_numbers: List of atomic numbers of the atoms in the molecule.
    - coordinates: List of atomic coordinates in bohr units.
    - option (optional): xTB method to use. Default is "GFN1-xTB".
    - charge (optional): Charge of the molecule.
    - uhf (optional): Total electronic spin (NOT MULTIPLICITY!) of the molecule.
    - cutoff (optional): Cutoff value for the matrices. Values below this
        cutoff will be set to zero.
    - spin_pol (optional): If True, returns matrices for spin-polarized
        calculations. Default is False.
    - get_energy (optional): If True, returns the total energy of the molecule.
    - get_forces (optional): If True, returns the gradient of the energy

    Output:
    - If `spin_pol = True`, returns {F_a, F_b, P_a, P_b, S, H}
    - If `spin_pol = False`, returns {F, P, S, H}
    - If `get_energy = True`, adds `energy` field to the output.
    - If `get_gradient = True`, adds `gradient` field to the output.
    - If `get_dipole = True`, adds `dipole` field to the output.
    - If `get_partial_charges = True`, adds `partial_charges` field to the output.
    """

    # Make sure to input coordinates with bohr units.
    calc = Calculator(
        method=option,
        numbers=element_numbers,
        positions=coordinates,
        charge=charge,
        uhf=uhf,
        **kwargs
    )
    if spin_pol:
        calc.add("spin-polarization", 1.0)
    if cpcm_epsilon is not None:
        calc.add("cpcm-solvation", cpcm_epsilon)
    if electronic_temperature is not None:
        calc.set("temperature", electronic_temperature * 3.166808578545117e-6) # K to Hartree
    if not verbosity:
        calc.set("verbosity", 0)
    calc.set("save-integrals", 1)
    res = calc.singlepoint()

    S = res.get("overlap-matrix")  # (nao, nao)
    H = res.get("hamiltonian-matrix")  # (nao, nao)
    P = res.get("density-matrix")  # (nao, nao) or (2, nao, nao)
    E = res.get("orbital-energies")  # (nao) or (2, nao)
    C = res.get("orbital-coefficients")  # (nao, nao) or (2, nao, nao)
    if spin_pol:
        F_a = S.dot(C[0]).dot(np.diag(E[0])).dot(LA.inv(C[0]))
        F_b = S.dot(C[1]).dot(np.diag(E[1])).dot(LA.inv(C[1]))
        res_dict = {"F_a": F_a, "F_b": F_b, "P_a": P[0], "P_b": P[1], "S": S, "H": H}
    else:
        F = S.dot(C).dot(np.diag(E)).dot(LA.inv(C))
        res_dict = {"F": F, "P": P, "S": S, "H": H}

    if get_energy:
        res_dict["energy"] = res.get("energy") # Ha
    if get_forces:
        res_dict["force"] = res.get("gradient") # Ha/bohr
    if get_dipole:
        res_dict["dipole"] = res.get("dipole") # elementary_charge*bohr
    if get_partial_charges:
        res_dict["partial_charges"] = res.get("charges") # e

    # Correcting orbital order for qcore's convention
    perm_map = _get_perm_map(element_numbers)

    if spin_pol:
        mat_keys = ["F_a", "F_b", "P_a", "P_b", "S", "H"]
    else:
        mat_keys = ["F", "P", "S", "H"]

    for m in mat_keys:
        if cutoff is not None:
            res_dict[m] = np.where(np.abs(res_dict[m]) <= cutoff, 0, res_dict[m])
        res_dict[m] = apply_perm_map(res_dict[m], perm_map)

    return res_dict


_ANGSTROM_TO_BOHR = 1.8897259886


class GFN1xTBInterface(QMMInterface):
    """
    QMM interface for GFN1-xTB via tblite (`generate_xtb_features`).
    Positions are passed in Å (ASE); tblite is called in bohr.
    """

    def __init__(
        self,
        config: AOConfig,
        method: str = "GFN1-xTB",
        spin_pol: bool = True,
        cutoff: float = 1e-12,
        tblite_build_path: str | None = None,
        device: str = "cpu",
        verbosity: bool = False,
    ):
        super().__init__()
        if not _TBLITE_AVAILABLE:
            raise ImportError(
                "tblite is required for GFN1xTBInterface. Install with: pip install tblite"
            )
        # Only needed for from-source tblite builds; pip/conda installs find
        # libtblite.so via normal loader resolution.
        if tblite_build_path is not None:
            existing = os.environ.get("LD_LIBRARY_PATH", "")
            os.environ["LD_LIBRARY_PATH"] = f"{tblite_build_path}:{existing}" if existing else tblite_build_path
        self.graphgen = GraphLoader(config, load_onebody=False)
        self.method = method
        self.spin_pol = spin_pol
        self.cutoff = cutoff
        self.device = torch.device(device)
        self.verbosity = verbosity
        self.energy_coeff = get_unit_conversion("hartree", config.output_unit)
        self.forces_coeff = get_unit_conversion("hartree/bohr", config.output_force_unit)
        if device != "cpu":
            self.graphgen.to(self.device)

    def _scf(
        self,
        numbers,
        positions,  # angstrom
        charge=0,
        uhf=0,
        e_field=None,
        epsilon_r=None,
        solvent=None,
        solvation_model=None,
        get_energy=None,
        get_forces=None,
    ) -> dict:
        if e_field is not None:
            raise NotImplementedError("Electric field is not supported for GFN1-xTB/tblite yet.")
        if solvent is not None and epsilon_r is not None:
            raise ValueError("epsilon_r and solvent cannot both be provided for GFN1-xTB.")

        positions_bohr = np.asarray(positions, dtype=float) * _ANGSTROM_TO_BOHR
        xtb_res = generate_xtb_features(
            numbers,
            positions_bohr,
            option=self.method,
            charge=charge,
            uhf=uhf,
            cpcm_epsilon=epsilon_r,
            cutoff=self.cutoff,
            spin_pol=self.spin_pol,
            get_energy=get_energy,
            get_forces=get_forces,
            verbosity=self.verbosity,
        )

        if self.spin_pol:
            res = {
                "F_a": xtb_res["F_a"],
                "F_b": xtb_res["F_b"],
                "P_a": xtb_res["P_a"],
                "P_b": xtb_res["P_b"],
                "S": xtb_res["S"],
                "H": xtb_res["H"],
            }
        else:
            res = {
                "F_a": xtb_res["F"],
                "F_b": xtb_res["F"],
                "P_a": 0.5 * xtb_res["P"],
                "P_b": 0.5 * xtb_res["P"],
                "S": xtb_res["S"],
                "H": xtb_res["H"],
            }

        if get_energy:
            res["energy"] = xtb_res["energy"] * self.energy_coeff
        if get_forces:
            res["forces"] = -xtb_res["force"] * self.forces_coeff
        res["additional_info"] = {}
        return res

    def calculate(
        self,
        atoms: Atoms,
        two_body_features: List[str],
        get_energy: bool = False,
        get_forces: bool = False,
        edge_padding_size: int = 64,
        max_neighbors: int = 64,
    ) -> MolFeature:
        mult = atoms.info.get("spin", None) or 1
        mult = mult or 1
        charge = atoms.info.get("charge", 0)
        epsilon_r = atoms.info.get("epsilon_r", None)
        solvent = atoms.info.get("solvent", "vacuum")
        numbers = atoms.get_atomic_numbers()
        positions = atoms.get_positions()
        symbols = atoms.get_chemical_symbols()
        spin = mult - 1

        scf_result = self._scf(
            numbers=numbers,
            positions=positions,
            charge=charge,
            uhf=spin,
            epsilon_r=epsilon_r,
            solvent=solvent,
            get_energy=get_energy,
            get_forces=get_forces,
        )

        molfeat = MolFeature(
            z=torch.from_numpy(numbers),
            pos=torch.from_numpy(positions),
            charge=torch.tensor(charge).unsqueeze(0),
            spin=torch.tensor(spin).unsqueeze(0),
            solvent=torch.tensor([0] * len(numbers)),
            base_label=torch.tensor(scf_result["energy"], dtype=torch.float64).unsqueeze(0) if get_energy else None,
            base_forces=torch.tensor(scf_result["forces"], dtype=torch.float64) if get_forces else None,
            symbols=symbols,
            feat_2body=torch.stack(
                [torch.from_numpy(scf_result[M]) for M in two_body_features],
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

