import numpy as np
import pytest

from trustdoc.models.numpy_nn.gradient_check import (
    gradient_check,
)
from trustdoc.models.numpy_nn.losses import cross_entropy
from trustdoc.models.numpy_nn.mlp import NumpyMLP


@pytest.fixture
def model():
    return NumpyMLP(
        input_dim=5,
        hidden_dim1=8,
        hidden_dim2=6,
        output_dim=4,
        seed=42,
    )


@pytest.fixture
def batch():
    rng = np.random.default_rng(42)

    x = rng.normal(size=(8, 5)).astype(np.float32)
    y = np.arange(8) % 4

    return x, y


def test_gradient_keys(model, batch):
    x, y = batch

    model.forward(x)
    gradients = model.backward(y)

    assert set(gradients) == set(model.params)


def test_gradient_shapes(model, batch):
    x, y = batch

    model.forward(x)
    gradients = model.backward(y)

    for name, parameter in model.params.items():
        assert gradients[name].shape == parameter.shape


def test_finite_gradients(model, batch):
    x, y = batch

    model.forward(x)
    gradients = model.backward(y)

    for gradient in gradients.values():
        assert np.isfinite(gradient).all()


def test_backward_without_forward(model):
    with pytest.raises(RuntimeError):
        model.backward(np.array([0, 1]))


def test_invalid_target_size(model, batch):
    x, _ = batch

    model.forward(x)

    with pytest.raises(ValueError):
        model.backward(np.array([0, 1]))


def test_invalid_class_index(model, batch):
    x, y = batch

    model.forward(x)

    y = y.copy()
    y[0] = 10

    with pytest.raises(ValueError):
        model.backward(y)


def test_backward_preserves_parameters(model, batch):
    x, y = batch

    original = {name: value.copy() for name, value in model.params.items()}

    model.forward(x)
    model.backward(y)

    for name, value in original.items():
        np.testing.assert_array_equal(value, model.params[name])


def test_gradient_descent_reduces_loss(model, batch):
    x, y = batch

    initial_loss = cross_entropy(model.forward(x), y)

    gradients = model.backward(y)

    for name in model.params:
        model.params[name] -= 0.01 * gradients[name]

    updated_loss = cross_entropy(model.forward(x), y)

    assert updated_loss < initial_loss


def test_numerical_gradient_check(model, batch):
    x, y = batch

    errors = gradient_check(model, x, y)

    for name, error in errors.items():
        assert error < 1e-6, f"{name}: gradient error {error}"


def test_gradient_check_preserves_parameters(model, batch):
    x, y = batch

    original = {name: value.copy() for name, value in model.params.items()}

    gradient_check(model, x, y)

    for name, value in original.items():
        np.testing.assert_array_equal(value, model.params[name])

        assert model.params[name].dtype == np.float32
