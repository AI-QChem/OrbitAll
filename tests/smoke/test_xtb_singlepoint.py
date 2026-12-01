"""GFN1-xTB singlepoint on H2O, direct and via the orbitall wrapper."""
from __future__ import annotations

import numpy as np
import pytest


pytestmark = pytest.mark.smoke


WATER_NUMBERS = np.array([8, 1, 1], dtype=np.int64)
WATER_POSITIONS_ANG = np.array(
    [
        [0.0000, 0.0000, 0.0000],
        [0.7572, 0.5860, 0.0000],
        [-0.7572, 0.5860, 0.0000],
    ],
    dtype=np.float64,
)
# Reference GFN1-xTB energy at this geometry is ~-5.77 Ha.
EXPECTED_ENERGY_RANGE = (-6.0, -5.5)


def test_tblite_direct_water_singlepoint() -> None:
    from tblite.interface import Calculator

    bohr = 1.8897259886
    calc = Calculator(
        "GFN1-xTB",
        WATER_NUMBERS,
        WATER_POSITIONS_ANG * bohr,
        charge=0.0,
        uhf=0,
    )
    calc.set("verbosity", 0)
    res = calc.singlepoint()
    energy = float(res.get("energy"))
    assert EXPECTED_ENERGY_RANGE[0] < energy < EXPECTED_ENERGY_RANGE[1], (
        f"GFN1-xTB energy for H2O = {energy:.6f} Ha, expected in "
        f"{EXPECTED_ENERGY_RANGE}"
    )


def test_gfn1_interface_water_singlepoint() -> None:
    from orbitall.interface.gfn1xtb import GFN1xTBInterface
    from orbitall.models.orbitall.config import AOConfig

    config = AOConfig(output_unit="hartree", output_force_unit="hartree/bohr")
    iface = GFN1xTBInterface(config=config, verbosity=False)
    res = iface._scf(
        WATER_NUMBERS,
        WATER_POSITIONS_ANG,
        charge=0,
        uhf=0,
        get_energy=True,
    )
    energy = float(res["energy"])
    assert EXPECTED_ENERGY_RANGE[0] < energy < EXPECTED_ENERGY_RANGE[1]
    # H2O in GFN1-xTB has 8 AOs (O: 2s+2p, H: 1s + polarization).
    assert res["S"].shape == (8, 8)
    assert res["H"].shape == (8, 8)
    np.testing.assert_allclose(np.diag(res["S"]), 1.0, atol=1e-6)
    np.testing.assert_allclose(res["S"], res["S"].T, atol=1e-10)
