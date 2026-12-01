"""Shared pytest configuration for the OrbitAll test suite.

Layout:
    tests/smoke/        fast install-validation; runs on every Docker build
    tests/interface/    unit tests for orbitall.interface.*
    tests/models/       unit tests for orbitall.models.* (model init/train)
    tests/util/         unit tests for orbitall.util.* (data tests are marked
                        @integration and skip when preprocessed data is absent)

Markers (registered in pyproject.toml):
    smoke         must pass for the install to be considered usable
    integration   exercises real data, GPU, or external state
"""
from __future__ import annotations

import os

import pytest


# ---- CLI options ---------------------------------------------------------
def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--smoke", action="store_true", default=False,
        help="Run only the smoke suite (alias for `-m smoke`).",
    )
    parser.addoption(
        "--integration", action="store_true", default=False,
        help="Run integration tests (default: skipped).",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip @integration tests unless `--integration` is passed."""
    if config.getoption("--integration"):
        return
    skip_integration = pytest.mark.skip(reason="needs --integration")
    for item in items:
        if "integration" in item.keywords:
            item.add_marker(skip_integration)


def pytest_configure(config: pytest.Config) -> None:
    if config.getoption("--smoke") and not config.getoption("markexpr"):
        config.option.markexpr = "smoke"


# ---- Model fixture (used by tests/models/) -------------------------------
MODEL_CONFIG_MAP = {
    "orbitall": "orbitall_sample_config.json",
    "equiformer_v2": "equiformerv2_sample_config.json",
    "schnet": "schnet_sample_config.json",
    "painn": "painn_sample_config.json",
    "nequip": "nequip_sample_config.json",
    "dimenetpp": "dimenetpp_sample_config.json",
    "spookynet": "spookynet_sample_config.json",
}

@pytest.fixture(scope="function", params=MODEL_CONFIG_MAP.keys())
def model_fixture(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch):
    """Instantiate each registered model once per test, parametrized."""
    model_name = request.param

    from orbitall.util.config import setup_args
    from orbitall.util.models import get_model

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    config_path = os.path.join(repo_root, "config", MODEL_CONFIG_MAP[model_name])

    monkeypatch.setattr("sys.argv", ["prog", "--config-file", config_path])
    args = setup_args()
    model = get_model(args)

    assert model is not None, f"Failed to instantiate model: {model_name}"
    return model, model_name
