import torch
import numpy as np

from ase.atoms import Atoms

from typing import List
from orbitall.util.utilities import get_unit_conversion
from orbitall.util.data import MolFeature
    
class QMMInterface:
    """
    Interface for QMM calculations and graph generation.
    Define custom _scf() method and set self.graphgen to the graph generation function.
    
    Make sure you do correct unit conversions.
    ASE defaults to angstrom and eV, and most QMM packages use bohr and Hartree.
    """
    
    
    def __init__(self):
        self.ev_to_hartree = get_unit_conversion("eV", "hartree")
        self.graphgen = None
        
    def is_cuda(self):
        return next(self.graphgen.parameters()).is_cuda
    
    def to(self, device):
        self.graphgen.to(device)
        self.device = device
        
    def calculate(
        self,
    ) -> MolFeature:
        molfeat = MolFeature()
        return molfeat
    
    def _scf(
        self,
        numbers,
        positions, # in angstrom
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
        
        Should return energy and forces in eV and eV/angstrom, respectively.
        """
        # Implement the SCF calculation
        res = {
            "F_a": None,
            "F_b": None,
            "P_a": None,
            "P_b": None,
            "S": None,
            "H": None,
        }
        if get_energy:
            res["energy"] = None
        if get_forces:
            res["forces"] = None
        res["additional_info"] = {}
        return res