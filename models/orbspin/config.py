import enum
from typing import Callable, Dict, List
import argparse

import torch
from pydantic import BaseModel, Extra, computed_field
from qcm_ml.orbnet_equi.util.utilities import get_unit_conversion

def nlogabs(x):
    return -torch.log(torch.abs(x) + 1e-4)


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
    metadata_2body_so3: List[int] = [2, 1, 0, 0, 0]
    # The atomic representation metadata of the target property
    metadata_out_1body_o3: List[int] = [13, 0, 11, 0, 9, 0, 4, 0, 1, 0]

    shells_map: Dict[str, List[str]] = {
        "H": ["1s", "2s"],
        "He": ["1s"],
        "Li": ["2s", "2p", "2p", "2p"],
        "Be": ["2s", "2p", "2p", "2p"],
        "B": ["2s", "2p", "2p", "2p"],
        "C": ["2s", "2p", "2p", "2p"],
        "N": ["2s", "2p", "2p", "2p"],
        "O": ["2s", "2p", "2p", "2p"],
        "F": ["2s", "2p", "2p", "2p"],
    }

    cg_precision: torch.dtype = torch.float
    attn_heads: int = 8
    block_dim: int = 8

    # Label configurations
    label: str = None
    decoding_mode: str = "scalar"
    label_unit: str = "unitless"
    output_unit: str = "unitless"
    
    reduce_op: str = "sum"

    possible_elements: List[int] = [1, 6, 7, 8, 9]
    to_interleaved: bool = True
    linear_shift: bool = False
    charge_shift: bool = False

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
    finetune: bool = False
    multitask: bool = False
    
    # If multitask, specify the tasks here
    tasks: List[Dict] = []
    # task = {
    #     "task_name": "task_name",
    #     "decoding_mode": "scalar",
    #     "out_dim": 1,
    #     "reduce_op": "sum",
    #     "charge_shift": False,
    #     "label": "label",
    #     "label_unit": "unitless",
    #     "output_unit": "unitless",
    #     "linear_shift": False,
    # }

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
