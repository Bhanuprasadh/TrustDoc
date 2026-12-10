import numpy as np
import pytest
import torch
from torch.nn import functional as F

from trustdoc.models.numpy_nn.losses import cross_entropy
from trustdoc.models.numpy_nn.mlp import NumpyMLP
from trustdoc.models.numpy_nn.optimizers import SGD
from trustdoc.models.torch_nn.conversion import (
    export_numpy_parameters,
    load_numpy_parameters,
)
from trustdoc.models.torch_nn.mlp import TorchMLP


@pytest.fixture
def setup():
    rng = np.random.default_rng(42)

    x = rng.normal(size=(16, 20)).astype(np.float32)
    y = np.arange(16, dtype=np.int64) % 4

    numpy_model = NumpyMLP(seed=42)
    torch_model = TorchMLP(seed=42)

    load_numpy_parameters(numpy_model, torch_model)

    return numpy_model, torch_model, x, y


def test_parameter_transfer(setup):
    numpy_model, torch_model, _, _ = setup

    exported = export_numpy_parameters(torch_model)

    for name, value in numpy_model.params.items():
        np.testing.assert_array_equal(value, exported[name])


def test_forward_equivalence(setup):
    numpy_model, torch_model, x, _ = setup

    expected = numpy_model.forward(x)

    actual = torch_model(torch.from_numpy(x)).detach().numpy()

    np.testing.assert_allclose(expected, actual, atol=1e-6, rtol=1e-5)


def test_probability_equivalence(setup):
    numpy_model, torch_model, x, _ = setup

    expected = numpy_model.predict_proba(x)

    actual = torch_model.predict_proba(torch.from_numpy(x)).numpy()

    np.testing.assert_allclose(expected, actual, atol=1e-6, rtol=1e-5)


def test_loss_equivalence(setup):
    numpy_model, torch_model, x, y = setup

    expected = cross_entropy(numpy_model.forward(x), y)

    actual = F.cross_entropy(
        torch_model(torch.from_numpy(x)),
        torch.from_numpy(y),
    ).item()

    np.testing.assert_allclose(expected, actual, atol=1e-6)


def test_gradient_equivalence(setup):
    numpy_model, torch_model, x, y = setup

    numpy_model.forward(x)
    gradients = numpy_model.backward(y)

    loss = F.cross_entropy(
        torch_model(torch.from_numpy(x)),
        torch.from_numpy(y),
    )

    loss.backward()

    layers = (
        torch_model.fc1,
        torch_model.fc2,
        torch_model.fc3,
    )

    for index, layer in enumerate(layers, start=1):
        np.testing.assert_allclose(
            gradients[f"W{index}"],
            layer.weight.grad.numpy().T,
            atol=1e-6,
            rtol=1e-5,
        )

        np.testing.assert_allclose(
            gradients[f"b{index}"],
            layer.bias.grad.numpy(),
            atol=1e-6,
            rtol=1e-5,
        )


def test_optimizer_equivalence(setup):
    numpy_model, torch_model, x, y = setup

    numpy_model.forward(x)
    gradients = numpy_model.backward(y)

    SGD(0.01).step(numpy_model.params, gradients)

    optimizer = torch.optim.SGD(
        torch_model.parameters(),
        lr=0.01,
    )

    optimizer.zero_grad()

    loss = F.cross_entropy(
        torch_model(torch.from_numpy(x)),
        torch.from_numpy(y),
    )

    loss.backward()
    optimizer.step()

    exported = export_numpy_parameters(torch_model)

    for name, value in numpy_model.params.items():
        np.testing.assert_allclose(
            value,
            exported[name],
            atol=1e-6,
            rtol=1e-5,
        )
