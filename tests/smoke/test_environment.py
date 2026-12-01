"""Verify external dependencies are wired up. No GPU, no orbitall code."""
from __future__ import annotations

import os
import shutil
import subprocess

import pytest


pytestmark = pytest.mark.smoke


def test_torch_imports() -> None:
    import torch  # noqa: F401


def test_torch_cuda_runtime_available() -> None:
    import torch

    assert torch.version.cuda is not None, "torch was built without CUDA support"


def test_gpu_attached() -> None:
    """Skips at build time (no `--gpus all`); asserts when run on a GPU host."""
    import torch

    if not torch.cuda.is_available():
        pytest.skip("no GPU attached; pass `--gpus all` to docker run to test")
    x = torch.randn(8, 8, device="cuda")
    assert (x @ x.T).is_cuda


def test_pyg_companion_wheels_import() -> None:
    import torch_cluster  # noqa: F401
    import torch_scatter  # noqa: F401
    import torch_sparse  # noqa: F401


def test_tblite_python_bindings() -> None:
    from tblite.interface import Calculator  # noqa: F401


def test_xtb_binary_on_path() -> None:
    path = shutil.which("xtb")
    assert path is not None, "`xtb` not found on PATH"
    out = subprocess.check_output(["xtb", "--version"], text=True)
    assert "xtb version" in out.lower()


def test_gxtb_binary_supports_gxtb_flag() -> None:
    out = subprocess.run(
        ["xtb", "--help"], capture_output=True, text=True, check=True
    )
    assert "--gxtb" in (out.stdout + out.stderr)


def test_gxtb_bin_dir_env_set() -> None:
    path = os.environ.get("GXTB_BIN_DIR")
    if path is None:
        pytest.skip("GXTB_BIN_DIR not set; only required in the Docker image")
    assert os.path.isfile(os.path.join(path, "xtb")), f"no xtb under {path}"
