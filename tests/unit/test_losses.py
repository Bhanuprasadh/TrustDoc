import numpy as np

from trustdoc.models.numpy_nn.losses import (
    cross_entropy,
    cross_entropy_gradient,
)


def test_uniform_cross_entropy():
    logits = np.zeros((3, 4))
    targets = np.array([0, 1, 2])

    loss = cross_entropy(logits, targets)

    assert np.isclose(loss, np.log(4))


def test_correct_prediction_low_loss():
    logits = np.array([[20.0, 0.0, 0.0, 0.0]])
    targets = np.array([0])

    assert cross_entropy(logits, targets) < 1e-6


def test_incorrect_prediction_high_loss():
    logits = np.array([[20.0, 0.0, 0.0, 0.0]])
    targets = np.array([1])

    assert cross_entropy(logits, targets) > 10


def test_cross_entropy_numerical_stability():
    logits = np.array([[1000.0, -1000.0, 0.0, 0.0]])
    targets = np.array([1])

    assert np.isfinite(cross_entropy(logits, targets))


def test_gradient_shape():
    logits = np.zeros((5, 4))
    targets = np.array([0, 1, 2, 3, 0])

    gradient = cross_entropy_gradient(logits, targets)

    assert gradient.shape == logits.shape


def test_gradient_sum():
    logits = np.array([[1.0, 2.0, 3.0, 4.0]])
    targets = np.array([2])

    gradient = cross_entropy_gradient(logits, targets)

    np.testing.assert_allclose(
        gradient.sum(axis=1),
        0.0,
        atol=1e-10,
    )


def test_loss_gradient_numerically():
    logits = np.array([[0.2, -0.4, 0.8, 0.1]])
    targets = np.array([2])

    analytical = cross_entropy_gradient(logits, targets)

    numerical = np.zeros_like(logits)
    epsilon = 1e-5

    for index in np.ndindex(logits.shape):
        positive = logits.copy()
        negative = logits.copy()

        positive[index] += epsilon
        negative[index] -= epsilon

        numerical[index] = (
            cross_entropy(positive, targets) - cross_entropy(negative, targets)
        ) / (2 * epsilon)

    np.testing.assert_allclose(
        analytical,
        numerical,
        rtol=1e-5,
        atol=1e-7,
    )
