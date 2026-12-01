"""Every top-level orbitall module must import cleanly."""
from __future__ import annotations

import importlib

import pytest


pytestmark = pytest.mark.smoke


# Modules that must import on any install (no optional deps).
CORE_MODULES = [
    "orbitall",
    "orbitall.interface.gfn1xtb",
    "orbitall.interface.gxtb",
    "orbitall.interface.ase",
    "orbitall.interface.qmm_interface",
    "orbitall.models.orbitall.config",
    "orbitall.util.data",
    "orbitall.util.utilities",
]


@pytest.mark.parametrize("module", CORE_MODULES)
def test_module_imports(module: str) -> None:
    importlib.import_module(module)


def test_interfaces_constructible_without_kwargs() -> None:
    """Both xTB interfaces instantiate with default arguments."""
    from orbitall.interface.gfn1xtb import GFN1xTBInterface
    from orbitall.interface.gxtb import GxTBInterface
    from orbitall.models.orbitall.config import AOConfig

    config = AOConfig(output_unit="hartree", output_force_unit="hartree/bohr")
    GFN1xTBInterface(config=config, verbosity=False)
    GxTBInterface(config=config, quiet=True)
