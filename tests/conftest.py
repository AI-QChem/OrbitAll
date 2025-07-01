import pytest
import os
import sys

# Ensure the project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from util.models import get_model
from util.config import setup_args

def pytest_addoption(parser):
    parser.addoption(
        "--fast", action="store_true", default=False, help="Run only quick tests"
    )
    parser.addoption(
        "--full", action="store_true", default=False, help="Run full tests"
    )

def pytest_configure(config):
    config.addinivalue_line("markers", "fast: mark tests as fast")

# Map each model name to its sample config file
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
def model_fixture(request, monkeypatch):
    """
    Pytest fixture that initializes a model once per function and reuses it within that test.
    """
    model_name = request.param
    config_path = os.path.join(
        os.path.dirname(__file__), "..", "config", MODEL_CONFIG_MAP[model_name]
    )

    # Monkeypatch sys.argv to load the correct config file
    monkeypatch.setattr("sys.argv", ["prog", "--config-file", config_path])
    args = setup_args()
    model = get_model(args)
    
    assert model is not None, f"Failed to instantiate model: {model_name}"
    
    return model, model_name  # Return both the model and its name
