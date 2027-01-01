import pytest
import torch
from torch.nn import functional as F

from trustdoc.models.torch_nn.losses import (
    balanced_class_weights,
)
from trustdoc.models.torch_nn.mlp import TorchMLP
from trustdoc.models.torch_nn.trainer import train


def test_balanced_distribution():
    y = torch.tensor([0, 0, 1, 1])

    weights = balanced_class_weights(y, 2)

    torch.testing.assert_close(
        weights,
        torch.ones(2),
    )


def test_imbalanced_distribution():
    y = torch.tensor([0, 0, 0, 1])

    weights = balanced_class_weights(y, 2)

    torch.testing.assert_close(
        weights,
        torch.tensor([2 / 3, 2.0]),
    )


def test_minority_weight():
    y = torch.tensor([0, 0, 0, 1])

    weights = balanced_class_weights(y, 2)

    assert weights[1] > weights[0]


def test_funsd_weights():
    counts = torch.tensor([335, 2574, 2278, 707])

    y = torch.repeat_interleave(
        torch.arange(4),
        counts,
    )

    weights = balanced_class_weights(y, 4)

    expected = 5894 / (4 * counts.float())

    torch.testing.assert_close(weights, expected)


def test_equal_total_class_contribution():
    y = torch.tensor([0, 0, 0, 1])

    weights = balanced_class_weights(y, 2)

    contributions = torch.bincount(y).float() * weights

    torch.testing.assert_close(
        contributions,
        torch.tensor([2.0, 2.0]),
    )


def test_uniform_weights_preserve_loss():
    logits = torch.tensor(
        [
            [2.0, 1.0],
            [1.0, 2.0],
        ]
    )

    y = torch.tensor([0, 1])

    expected = F.cross_entropy(logits, y)

    actual = F.cross_entropy(
        logits,
        y,
        weight=torch.ones(2),
    )

    torch.testing.assert_close(expected, actual)


@pytest.mark.parametrize(
    ("targets", "classes"),
    [
        ([], 2),
        ([0, 0], 2),
        ([-1, 0], 2),
        ([0, 2], 2),
        ([0, 1], 0),
    ],
)
def test_invalid_targets(targets, classes):
    y = torch.tensor(targets, dtype=torch.long)

    with pytest.raises(ValueError):
        balanced_class_weights(y, classes)


def test_weighted_training():
    generator = torch.Generator().manual_seed(42)

    x = torch.randn(40, 5, generator=generator)

    y = torch.tensor([0] * 30 + [1] * 10)

    model = TorchMLP(
        input_dim=5,
        hidden_dim1=16,
        hidden_dim2=8,
        output_dim=2,
    )

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=0.01,
    )

    weights = balanced_class_weights(y, 2)

    history, best_epoch, steps = train(
        model,
        optimizer,
        x,
        y,
        x,
        y,
        epochs=2,
        batch_size=10,
        verbose=False,
        class_weights=weights,
    )

    assert len(history) == 2
    assert 1 <= best_epoch <= 2
    assert steps == 8
