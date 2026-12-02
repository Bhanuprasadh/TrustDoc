import numpy as np
import pytest

from trustdoc.models.numpy_nn.mlp import NumpyMLP


@pytest.fixture
def model():
    return NumpyMLP(seed=42)


@pytest.fixture
def inputs():
    rng = np.random.default_rng(42)

    return rng.normal(size=(16, 20)).astype(np.float32)


def test_parameter_count(model):
    assert model.count_parameters() == 3556


def test_parameter_shapes(model):
    assert model.params["W1"].shape == (20, 64)
    assert model.params["W2"].shape == (64, 32)
    assert model.params["W3"].shape == (32, 4)


def test_bias_initialization(model):
    for name in ("b1", "b2", "b3"):
        assert np.all(model.params[name] == 0)


def test_forward_shape(model, inputs):
    assert model.forward(inputs).shape == (16, 4)


def test_forward_finite(model, inputs):
    assert np.isfinite(model.forward(inputs)).all()


def test_probability_sum(model, inputs):
    probabilities = model.predict_proba(inputs)

    np.testing.assert_allclose(
        probabilities.sum(axis=1),
        1.0,
        atol=1e-6,
    )


def test_probability_range(model, inputs):
    probabilities = model.predict_proba(inputs)

    assert np.all(probabilities >= 0)
    assert np.all(probabilities <= 1)


def test_prediction_shape(model, inputs):
    assert model.predict(inputs).shape == (16,)


def test_prediction_range(model, inputs):
    predictions = model.predict(inputs)

    assert np.all(predictions >= 0)
    assert np.all(predictions < 4)


def test_cache_shapes(model, inputs):
    model.forward(inputs)

    assert model.cache["Z1"].shape == (16, 64)
    assert model.cache["A1"].shape == (16, 64)
    assert model.cache["Z2"].shape == (16, 32)
    assert model.cache["A2"].shape == (16, 32)
    assert model.cache["Z3"].shape == (16, 4)


def test_reproducibility(inputs):
    first = NumpyMLP(seed=42)
    second = NumpyMLP(seed=42)

    np.testing.assert_array_equal(
        first.forward(inputs),
        second.forward(inputs),
    )


def test_invalid_input_dimension(model):
    with pytest.raises(ValueError):
        model.forward(np.zeros((16, 10)))


def test_invalid_input_rank(model):
    with pytest.raises(ValueError):
        model.forward(np.zeros(20))


def test_zero_input(model):
    x = np.zeros((1, 20), dtype=np.float32)

    np.testing.assert_allclose(
        model.predict_proba(x),
        0.25,
    )
