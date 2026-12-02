import numpy as np
import pytest

from trustdoc.models.numpy_nn.mlp import NumpyMLP
from trustdoc.models.numpy_nn.optimizers import SGD
from trustdoc.models.numpy_nn.trainer import evaluate, train


@pytest.fixture
def dataset():
    rng = np.random.default_rng(42)

    x = rng.normal(size=(80, 5)).astype(np.float32)
    y = (x[:, 0] > 0).astype(np.int64)

    return x[:64], y[:64], x[64:], y[64:]


@pytest.fixture
def model():
    return NumpyMLP(
        input_dim=5,
        hidden_dim1=16,
        hidden_dim2=8,
        output_dim=2,
        seed=42,
    )


def test_evaluation_metrics(model, dataset):
    x, y, _, _ = dataset

    metrics = evaluate(model, x, y)

    assert set(metrics) == {"loss", "accuracy", "macro_f1"}

    assert np.isfinite(metrics["loss"])
    assert 0 <= metrics["accuracy"] <= 1
    assert 0 <= metrics["macro_f1"] <= 1


def test_training_history(model, dataset):
    history, best_epoch = train(
        model,
        SGD(),
        *dataset,
        epochs=3,
        batch_size=16,
        verbose=False,
    )

    assert len(history) == 3
    assert 1 <= best_epoch <= 3


def test_optimizer_steps(model, dataset):
    optimizer = SGD()

    train(
        model,
        optimizer,
        *dataset,
        epochs=3,
        batch_size=20,
        verbose=False,
    )

    assert optimizer.steps == 12


def test_training_reduces_loss(model, dataset):
    history, _ = train(
        model,
        SGD(0.05),
        *dataset,
        epochs=30,
        batch_size=16,
        verbose=False,
    )

    assert history[-1]["train_loss"] < history[0]["train_loss"]


def test_best_checkpoint_restored(model, dataset):
    _, _, x_val, y_val = dataset

    history, best_epoch = train(
        model,
        SGD(),
        *dataset,
        epochs=5,
        verbose=False,
    )

    metrics = evaluate(model, x_val, y_val)

    assert np.isclose(
        metrics["macro_f1"],
        history[best_epoch - 1]["val_macro_f1"],
    )

    assert np.isclose(
        metrics["macro_f1"],
        max(row["val_macro_f1"] for row in history),
    )


def test_invalid_epochs(model, dataset):
    with pytest.raises(ValueError):
        train(
            model,
            SGD(),
            *dataset,
            epochs=0,
            verbose=False,
        )
