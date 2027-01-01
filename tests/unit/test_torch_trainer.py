import pytest
import torch

from trustdoc.models.torch_nn.mlp import TorchMLP
from trustdoc.models.torch_nn.trainer import evaluate, train


@pytest.fixture
def setup():
    generator = torch.Generator().manual_seed(42)

    x = torch.randn(80, 5, generator=generator)
    y = (x[:, 0] > 0).long()

    model = TorchMLP(
        input_dim=5,
        hidden_dim1=16,
        hidden_dim2=8,
        output_dim=2,
    )

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=0.05,
    )

    return model, optimizer, x[:64], y[:64], x[64:], y[64:]


def test_evaluation_metrics(setup):
    model, _, x, y, _, _ = setup

    metrics = evaluate(model, x, y)

    assert set(metrics) == {"loss", "accuracy", "macro_f1"}

    assert metrics["loss"] >= 0
    assert 0 <= metrics["accuracy"] <= 1
    assert 0 <= metrics["macro_f1"] <= 1


def test_training_history(setup):
    history, _, _ = train(
        *setup,
        epochs=3,
        verbose=False,
    )

    assert len(history) == 3


def test_optimizer_steps(setup):
    _, _, steps = train(
        *setup,
        epochs=3,
        batch_size=20,
        verbose=False,
    )

    assert steps == 12


def test_training_reduces_loss(setup):
    model, _, x, y, _, _ = setup

    initial = evaluate(model, x, y)["loss"]

    history, _, _ = train(
        *setup,
        epochs=30,
        batch_size=16,
        verbose=False,
    )

    assert history[-1]["train_loss"] < initial


def test_best_checkpoint_restored(setup):
    model, _, _, _, x_val, y_val = setup

    history, best_epoch, _ = train(
        *setup,
        epochs=10,
        batch_size=16,
        verbose=False,
    )

    expected = max(row["val_macro_f1"] for row in history)

    actual = evaluate(model, x_val, y_val)["macro_f1"]

    assert actual == pytest.approx(expected)
    assert 1 <= best_epoch <= 10


@pytest.mark.parametrize(
    ("epochs", "batch_size"),
    [(0, 64), (10, 0)],
)
def test_invalid_configuration(setup, epochs, batch_size):
    with pytest.raises(ValueError):
        train(
            *setup,
            epochs=epochs,
            batch_size=batch_size,
            verbose=False,
        )
