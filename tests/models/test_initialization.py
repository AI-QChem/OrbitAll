import pytest

@pytest.mark.filterwarnings("ignore::DeprecationWarning", "ignore::FutureWarning")
def test_get_model(model_fixture):
    """
    Test that ensures the model is properly initialized.
    """
    model, model_name = model_fixture
    assert model is not None, f"Model {model_name} is None"
