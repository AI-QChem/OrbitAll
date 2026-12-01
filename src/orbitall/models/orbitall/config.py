import enum
from typing import Callable, Dict, List
import argparse

import torch
from pydantic import BaseModel, Extra, computed_field
from .util.utilities import get_unit_conversion

from pymatgen.core.periodic_table import Element

def nlogabs(x):
    return -torch.log(torch.abs(x) + 1e-4)

orbitals_per_shell = {"s": 1, "p": 3, "d": 5, "f": 7}

def _build_gfn1_shells_map() -> Dict[str, List[str]]:
    shells_map: Dict[str, List[str]] = {}
    for el in Element:
        Z, sym, block, n, grp = el.Z, el.symbol, el.block, el.row, el.group
        if not (1 <= Z <= 86):
            continue

        # build the “ns” / “np” / “nd” shells
        ss = [f"{n}s"] * orbitals_per_shell["s"]
        sp = [f"{n}p"] * orbitals_per_shell["p"]
        dn = [f"{n+1}d"] * orbitals_per_shell["d"]       # (n+1)d polarization
        d0 = [f"{n-1}d"] * orbitals_per_shell["d"]       # (n-1)d core

        # --- table rules ---
        if sym == "H":
            # H → ns, (n+1)s
            shells = [f"{n}s", f"{n+1}s"]
        elif sym == "He":
            # He → ns
            shells = ss
        elif 4 <= Z <= 9 or  grp == 1 or sym in {"Zn", "Cd", "Hg", "Tl", "Pb", "Bi", "Mg"}:
            # Be–F, group I, Zn/Cd/Hg, Tl–Bi, Mg → nsp
            shells = ss + sp
        elif block in {"s", "p"}:
            # groups II–VIII (i.e. s‐ and p‐block beyond the above) → nsp, (n+1)d
            shells = ss + sp + dn
        else:
            # transition metals & lanthanides (d- and f-block) → (n−1)d, nsp
            shells = ss + sp + d0

        shells_map[sym] = shells

    return shells_map

def _build_gxtb_shells_map():
    shells_map = {}
    for el in Element:
        Z, sym, block, n, grp = el.Z, el.symbol, el.block, el.row, el.group
        if not (1 <= Z <= 86):
            continue

        # build the “ns” / “np” / “nd” shells
        ss = [f"{n}s"] * orbitals_per_shell["s"]
        sp = [f"{n}p"] * orbitals_per_shell["p"]
        dn = [f"{n+1}d"] * orbitals_per_shell["d"]       # (n+1)d polarization
        d0 = [f"{n-1}d"] * orbitals_per_shell["d"]       # (n-1)d core

        # --- table rules ---
        if sym in {"H", "He"}:
            # He → ns
            shells = ss
        elif 3 <= Z <= 12 or  grp == 1 or sym in {"Zn", "Cd", "Hg", "Mg"}:
            # Be–F, group I, Zn/Cd/Hg, Mg → nsp
            shells = ss + sp
        elif block in {"s", "p"}:
            # groups II–VIII (i.e. s‐ and p‐block beyond the above) → nsp, (n+1)d
            shells = ss + sp + dn
        else:
            # transition metals & lanthanides (d- and f-block) → (n−1)d, nsp
            shells = ss + sp + d0

        shells_map[sym] = shells

    return shells_map

class NormType(str, enum.Enum):
    batch = "batch"
    layer = "layer"
    node = "node"

class TaskConfig(BaseModel):
    task_name: str = ""
    decoding_mode: str = "scalar"
    out_dim: int = 1
    reduce_op: str = "sum"
    charge_shift: bool = False

class AOConfig(BaseModel):
    run_name: str = "train"
    seed: int = 42

    # Paths
    datafile: List[str] = []
    checkpoint: str = None
    save: str = None
    config_file: str = None

    # Dataloader
    feature_grad: bool = (
        False  # Require feature gradients when using the differentiable graph generator
    )
    refit_shifts: bool = True  # Does not support targets other than energy

    # Feature pipeline
    # Distances are computed at runtime
    one_body_features: List[str] = ["F", "P", "S", "H"]
    two_body_features: List[str] = ["F", "P", "S", "H"]
    n_marker: int = 118

    # Default model hyper-parameters
    # dim: int = 256  # Width of hidden message passing layers
    output_dim: int = 1  # Dimension of targets, multi-task learning now supported
    ndim: int = len(one_body_features)  # Input dimension for nodes
    edim: int = len(two_body_features)  # Input dimension for edges
    erbf_dim: int = 16  # Number of basis functions for the edge layer
    n_conv: int = 4  # Number of message passing layers
    n_decoding: int = 4
    n_aux_decoding: int = 3
    enc_norm: str = NormType.batch
    graph_norm: str = NormType.node
    dec_norm: str = NormType.batch
    attn_heads: int = 8  # Number of attention heads in multi-head attention layers
    activation: str = "swish"

    # Training configurations
    # pair_training: bool = False
    conformer_loss_weight: float = 8

    refit_d3: bool = False
    distributed: bool = False

    # Data processing parameters
    max_mol: int = 100000
    max_val_mol: int = 1024
    max_test_mol: int = 100000

    device: torch.device = "cpu"
    num_workers: int = 0

    # Log-scale Cutoffs
    edge_cutoffs: Dict[str, float] = {
        "F": 12.0,
        "D": 12.0,
        "P": 12.0,
        "S": 12.0,
        "H": 12.0,
    }

    # Learning related configs
    batch_size: int = 64
    loss_type: str = "smoothL1"
    optimizer: str = "torch_adam"
    max_lr: float = 5e-4
    lr_scheduler: str = "linear_warmup_cosine_annealing"
    warmup_epoch: int = 100
    max_epoch: int = 300

    possible_atoms: List[int] = list(range(1, 119))
    possible_shells: List[str] = [
        "1s",
        "2p",
        "2s",
        "3d",
        "3p",
        "3s",
        "4d",
        "4p",
        "4s",
        "5d",
        "5p",
        "5s",
        "6d",
        "6p",
        "6s",
        "7d",
    ]  # sorted(list(flatten_shells))

    # spdfghi..., ranging from 0 to max_l
    # The number of channels per each angular momenta for one-body features
    metadata_in_1body_so3: List[int] = [16, 8, 4, 0, 0]
    # The number of channels per each angular momenta/parity for hidden one-body attributes
    metadata_1body_o3: List[int] = [128, 24, 48, 8, 24, 4, 12, 2, 6, 0]
    metadata_2body_so3: List[int] = [2, 1, 1, 0, 0]
    # The atomic representation metadata of the target property
    metadata_out_1body_o3: List[int] = [13, 0, 11, 0, 9, 0, 4, 0, 1, 0]
    edge_padding_size: int = 32
    max_neighbors: int = None

    shells_map: Dict[str, List[str]] = _build_gfn1_shells_map()

    cg_precision: torch.dtype = torch.float
    attn_heads: int = 8
    block_dim: int = 8

    # Label configurations
    label: str = None
    decoding_mode: str = "scalar"
    label_unit: str = "unitless"
    output_unit: str = "unitless"
    
    reduce_op: str = "sum"

    possible_elements: List[int] = list(range(1, 84))
    to_interleaved: bool = True
    linear_shift: bool = False
    charge_shift: bool = False
    normalize_feat: bool = False
    normalize_conv_node: bool = False
    attn_renorm: bool = False
    stable_decoding: bool = False # Made default for stability.
    decoding_stabilizer: str = "asinh" # "asinh" or "sign_log1p"

    # Openshell training
    openshell: bool = False
    train_mults: List[str] = None  # ["singlet", "doublet", "triplet"]
    val_mults: List[str] = None  # ["singlet", "doublet", "triplet"]
    test_mults: List[str] = None  # ["singlet", "doublet", "triplet"]
    shuffle_geoms: bool = True

    # Forces training
    forces: bool = False
    force_label: str = None
    label_force_unit: str = "hartree/bohr"
    output_force_unit: str = "hartree/bohr"

    orbital_features: bool = False
    # Should fill below if using orbital_features = True option.
    effective_temperatures: List[float] = [4., 16., 64., 256.]
    use_fermi_level: bool = False
    kernel_spins: List[int] = [0, 1] # 0 for alpha, 1 for beta
    feat_orbitals_name: str = "mo/xtb_orbitals"
    feat_occs_name: str = "mo/xtb_occupations"
    feat_eorbs_name: str = "mo/xtb_mo_energies"
    feat_lumo_name: str = "E_LUMO_XTB1_Ha"
    feat_homo_name: str = "E_HOMO_XTB1_Ha"
    feat_fermi_name: str = "mo/xtb_fermi_level"

    debug: bool = False
    
    class Config:
        arbitrary_types_allowed = True
        extra = Extra.allow
    
    @computed_field
    @property
    def label_coeff(self) -> float:
        return get_unit_conversion(self.label_unit, self.output_unit)
    
    @computed_field
    @property
    def force_coeff(self) -> float:
        return get_unit_conversion(self.label_force_unit, self.output_force_unit)
