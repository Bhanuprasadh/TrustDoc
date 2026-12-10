import pytest
import torch

from trustdoc.models.torch_nn.mlp import TorchMLP


def test_parameter_count():
    assert TorchMLP().count_parameters() == 3556


def test_forward_shape():
    model = TorchMLP()
    x = torch.randn(16, 20)

    assert model(x).shape == (16, 4)


def test_finite_logits():
    model = TorchMLP()
    x = torch.randn(16, 20)

    assert torch.isfinite(model(x)).all()


def test_probability_distribution():
    model = TorchMLP()
    probabilities = model.predict_proba(torch.randn(16, 20))

    torch.testing.assert_close(
        probabilities.sum(dim=1),
        torch.ones(16),
    )


def test_prediction_shape():
    model = TorchMLP()

    predictions = model.predict(torch.randn(16, 20))

    assert predictions.shape == (16,)


def test_zero_biases():
    model = TorchMLP()

    for layer in (model.fc1, model.fc2, model.fc3):
        assert torch.count_nonzero(layer.bias).item() == 0


def test_reproducibility():
    first = TorchMLP(seed=42)
    second = TorchMLP(seed=42)

    for a, b in zip(
        first.parameters(),
        second.parameters(),
        strict=True,
    ):
        torch.testing.assert_close(a, b)


def test_invalid_input_shape():
    model = TorchMLP()

    with pytest.raises(ValueError):
        model(torch.randn(16, 10))


def test_backward_gradients():
    model = TorchMLP()

    x = torch.randn(16, 20)
    y = torch.arange(16) % 4

    loss = torch.nn.functional.cross_entropy(model(x), y)

    loss.backward()

    for parameter in model.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
