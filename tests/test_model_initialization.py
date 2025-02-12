import pytest
import json
import os

from util.models import get_model
from util.config import setup_args

# Map each model name to its sample config file
MODEL_CONFIG_MAP = {
    "orbspin": "orbspin_sample_config.json",
    "equiformer_v2": "equiformerv2_sample_config.json",
    "schnet": "schnet_sample_config.json",
    "painn": "painn_sample_config.json",
    "nequip": "nequip_sample_config.json",
    "dimenetpp": "dimenetpp_sample_config.json",
    "spookynet": "spookynet_sample_config.json",
}

@pytest.mark.filterwarnings("ignore::DeprecationWarning", "ignore::FutureWarning")
@pytest.mark.parametrize("model_name", MODEL_CONFIG_MAP.keys())
def test_get_model(monkeypatch, model_name):
    config_path = os.path.join(
        os.path.dirname(__file__),
        "..",
        "config",
        MODEL_CONFIG_MAP[model_name]
    )
    # Monkeypatch sys.argv so setup_args loads the correct config file.
    monkeypatch.setattr("sys.argv", ["prog", "--config-file", config_path])
    args = setup_args()
    model = get_model(args)
    assert model is not None, f"Failed to instantiate model: {model_name}"