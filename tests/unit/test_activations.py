import numpy as np

from trustdoc.models.numpy_nn.activations import (
    relu,
    relu_derivative,
    softmax,
)


def test_relu():
    x = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])

    expected = np.array([0.0, 0.0, 0.0, 1.0, 2.0])

    np.testing.assert_array_equal(relu(x), expected)


def test_relu_derivative():
    x = np.array([-2.0, 0.0, 2.0])

    expected = np.array([0.0, 0.0, 1.0])

    np.testing.assert_array_equal(relu_derivative(x), expected)


def test_softmax_shape():
    logits = np.ones((5, 4))

    assert softmax(logits).shape == (5, 4)


def test_softmax_probability_sum():
    logits = np.array(
        [
            [1.0, 2.0, 3.0, 4.0],
            [4.0, 3.0, 2.0, 1.0],
        ]
    )

    probabilities = softmax(logits)

    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)


def test_softmax_uniform():
    logits = np.zeros((1, 4))

    np.testing.assert_allclose(softmax(logits), 0.25)


def test_softmax_numerical_stability():
    logits = np.array([[1000.0, 1001.0, 1002.0, 1003.0]])

    probabilities = softmax(logits)

    assert np.isfinite(probabilities).all()


def test_softmax_shift_invariance():
    logits = np.array([[1.0, 2.0, 3.0, 4.0]])

    np.testing.assert_allclose(
        softmax(logits),
        softmax(logits + 1000),
    )
