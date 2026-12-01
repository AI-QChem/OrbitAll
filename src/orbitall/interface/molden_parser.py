import re
from typing import Dict, List, Tuple
from pathlib import Path
from timeit import default_timer as timer

from scipy.linalg import fractional_matrix_power, solve
import numpy as np
try:
    from pyscf import scf, tools
except ImportError:
    print("pyscf is not installed. If you want to use g-xTB with Molden parser, please install it.")


from orbitall.util.utilities import run_quietly

class MoldenParser:
    def __init__(self):
        pass
    
    def __call__(self, molden_file: str):
        mol, E, C, occ = run_quietly(self.load_molden, molden_file)
        mats_dict = self._create_matrices(mol, E, C, occ)
        return mats_dict, mol
    
    def load_molden(self, molden_file: str):
        try:
            mol, E, C, occ, _, _ = tools.molden.load(molden_file)
            return mol, E, C, occ
        except Exception as e:
            new_molden_file = molden_file + ".new"
            self._split_molden_mo_by_spin(molden_file, new_molden_file)
            mol, E, C, occ, _, _ = tools.molden.load(new_molden_file)
            return mol, E, C, occ
        
    def _create_matrices(self, mol, E, C, occ):
        perm_map = self._get_perm_map(mol.atom_charges())
        c2s = mol.cart2sph_coeff()
        S_cart = mol.intor("int1e_ovlp")
        S_sph = self._c_to_sph(S_cart, c2s)
        H = mol.intor("int1e_kin_sph") + mol.intor("int1e_nuc_sph")
        C_a_orth = self._process_coeff(C[0], S_sph, S_cart, c2s)
        C_b_orth = self._process_coeff(C[1], S_sph, S_cart, c2s)
        F_a = self._get_fock_matrix(S_sph, C_a_orth, E[0])
        F_b = self._get_fock_matrix(S_sph, C_b_orth, E[1])
        P_a = self._get_density_matrix(C_a_orth, occ[0])
        P_b = self._get_density_matrix(C_b_orth, occ[1])
        return ({
            "F_a": self._apply_perm_map(F_a, perm_map),
            "F_b": self._apply_perm_map(F_b, perm_map),
            "P_a": self._apply_perm_map(P_a, perm_map),
            "P_b": self._apply_perm_map(P_b, perm_map),
            "S": self._apply_perm_map(S_sph, perm_map),
            "H": self._apply_perm_map(H, perm_map),
        })
    
    def _get_fock_matrix(self, S, C, E):
        return S.dot(C).dot(np.diag(E)).dot(C.T).dot(S)

    def _process_coeff(self, C, S_sph, S_cart, c2s):
        C_sph = solve(S_sph, c2s.T @ S_cart @ C, assume_a='pos')
        G_sph = C_sph.T.dot(S_sph).dot(C_sph)
        G_inv_sqrt = fractional_matrix_power(G_sph, -0.5)
        return C_sph.dot(G_inv_sqrt)

    def _get_density_matrix(self, C, occ):
        return C.dot(np.diag(occ)).dot(C.T)

    def _c_to_sph(self, M, c2s_c):
        return c2s_c.T.dot(M).dot(c2s_c)
    
    def _perm_map_s(self):
        return np.array([0])
    
    def _perm_map_sp(self):
        return np.array([0, 1, 3, 2]) # pyscf convention to qcore
    
    def _perm_map_spd(self):
        return np.array([0, 1, 3, 2, 8, 7, 6, 5, 4]) # pyscf convention to qcore
    
    def _is_s(self, el):
        return 1 <= el <= 2
    
    def _is_sp(self, el):
        if 3 <= el <= 12:
            return True
        elif el in {19, 37, 55, 30, 48, 80}: # Group 1 or Group 13.
            return True
        else:
            return False
    
    def _get_perm_map(self, element_numbers):
        pm = np.zeros(0, dtype=int)
        idx = 0
        for el in element_numbers:
            if self._is_s(el):
                pm_el = self._perm_map_s()
            elif self._is_sp(el):
                pm_el = self._perm_map_sp()
            else:
                pm_el = self._perm_map_spd()
            pm_el += idx
            n_orb = pm_el.shape[0]
            idx += n_orb
            pm = np.concatenate([pm, pm_el])
        return pm

    def _apply_perm_map(self, mat, perm_map):
        return mat[perm_map, :][:, perm_map]
    
    def _split_molden_mo_by_spin(self, molden_in: str | Path, molden_out: str | Path):
        molden_in = Path(molden_in)
        molden_out = Path(molden_out)

        lines = molden_in.read_text().splitlines(True)

        # Find the first [MO] section
        mo_start = None
        for i, line in enumerate(lines):
            if line.strip().upper() == "[MO]":
                mo_start = i
                break
        if mo_start is None:
            raise ValueError("No [MO] section found.")

        header = lines[:mo_start]  # everything before first [MO]
        mo_lines = lines[mo_start + 1 :]

        # Stop MO parsing if another section begins (rare but legal)
        def is_section_header(s: str) -> bool:
            s = s.strip()
            return s.startswith("[") and s.endswith("]") and len(s) >= 3

        # Split mo_lines into orbital blocks.
        # A block starts at a "Sym=" line and continues until next "Sym=" or next section header.
        blocks = []
        cur = []
        for line in mo_lines:
            if is_section_header(line):
                # End MO parsing at next section; keep tail for later
                break
            if line.strip().lower().startswith("sym="):
                if cur:
                    blocks.append(cur)
                cur = [line]
            else:
                if cur:
                    cur.append(line)
                else:
                    # stray lines before first Sym= (usually blank) – keep them with header later
                    # We'll attach them to the first block if present.
                    if line.strip():
                        # non-empty unexpected content
                        pass
        if cur:
            blocks.append(cur)

        if not blocks:
            raise ValueError("No MO orbital blocks found (expected 'Sym=' lines in [MO] section).")

        alpha_blocks, beta_blocks, other_blocks = [], [], []
        for blk in blocks:
            spin = None
            for l in blk:
                if l.strip().lower().startswith("spin="):
                    spin = l.split("=", 1)[1].strip().lower()
                    break
            if spin == "alpha":
                alpha_blocks.append(blk)
            elif spin == "beta":
                beta_blocks.append(blk)
            else:
                other_blocks.append(blk)

        if other_blocks:
            raise ValueError(
                f"Found {len(other_blocks)} MO blocks without Spin=Alpha/Beta. "
                "Cannot safely split."
            )
        if not alpha_blocks or not beta_blocks:
            raise ValueError(
                f"Need both alpha and beta blocks. Found alpha={len(alpha_blocks)}, beta={len(beta_blocks)}."
            )

        out = []
        out.extend(header)

        # Alpha MO section
        out.append("[MO]\n")
        for blk in alpha_blocks:
            out.extend(blk)
            if not blk[-1].endswith("\n"):
                out.append("\n")
            if blk[-1].strip() != "":
                out.append("\n")

        # Beta MO section
        out.append("[MO]\n")
        for blk in beta_blocks:
            out.extend(blk)
            if not blk[-1].endswith("\n"):
                out.append("\n")
            if blk[-1].strip() != "":
                out.append("\n")

        molden_out.write_text("".join(out))