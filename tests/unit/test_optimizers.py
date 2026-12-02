import numpy as np
import pytest

from trustdoc.models.numpy_nn.optimizers import SGD


def test_sgd_update():
    params = {"w": np.array([1.0, 2.0])}
    gradients = {"w": np.array([0.5, 1.0])}

    optimizer = SGD(learning_rate=0.1)
    optimizer.step(params, gradients)

    np.testing.assert_allclose(params["w"], [0.95, 1.9])


def test_step_count():
    params = {"w": np.ones(2)}
    gradients = {"w": np.ones(2)}

    optimizer = SGD()

    optimizer.step(params, gradients)
    optimizer.step(params, gradients)

    assert optimizer.steps == 2


@pytest.mark.parametrize("rate", [0, -0.01, np.nan, np.inf])
def test_invalid_learning_rate(rate):
    with pytest.raises(ValueError):
        SGD(learning_rate=rate)


def test_invalid_gradient_keys():
    optimizer = SGD()

    with pytest.raises(ValueError):
        optimizer.step(
            {"w": np.ones(2)},
            {"b": np.ones(2)},
        )


def test_invalid_gradient_shape():
    optimizer = SGD()

    with pytest.raises(ValueError):
        optimizer.step(
            {"w": np.ones(2)},
            {"w": np.ones(3)},
        )


def test_non_finite_gradient():
    optimizer = SGD()

    with pytest.raises(ValueError):
        optimizer.step(
            {"w": np.ones(2)},
            {"w": np.array([1.0, np.nan])},
        )


def test_invalid_update_preserves_parameters():
    params = {
        "w": np.ones(2),
        "b": np.ones(1),
    }

    gradients = {
        "w": np.ones(2),
        "b": np.array([np.nan]),
    }

    with pytest.raises(ValueError):
        SGD().step(params, gradients)

    np.testing.assert_array_equal(params["w"], np.ones(2))
