import numpy as np
import pytest

from trustdoc.models.numpy_nn.initialization import (
    he_initialization,
    xavier_initialization,
)


def test_he_shape():
    rng = np.random.default_rng(42)

    weights = he_initialization(20, 64, rng)

    assert weights.shape == (20, 64)


def test_xavier_shape():
    rng = np.random.default_rng(42)

    weights = xavier_initialization(32, 4, rng)

    assert weights.shape == (32, 4)


def test_he_variance():
    rng = np.random.default_rng(42)

    weights = he_initialization(512, 512, rng)

    assert np.isclose(
        weights.var(),
        2 / 512,
        rtol=0.05,
    )


def test_xavier_variance():
    rng = np.random.default_rng(42)

    weights = xavier_initialization(512, 256, rng)

    assert np.isclose(
        weights.var(),
        2 / (512 + 256),
        rtol=0.05,
    )


def test_reproducibility():
    first = he_initialization(20, 64, np.random.default_rng(42))

    second = he_initialization(20, 64, np.random.default_rng(42))

    np.testing.assert_array_equal(first, second)


def test_weight_dtype():
    weights = he_initialization(20, 64, np.random.default_rng(42))

    assert weights.dtype == np.float32


@pytest.mark.parametrize(
    "initializer",
    [he_initialization, xavier_initialization],
)
def test_invalid_dimensions(initializer):
    with pytest.raises(ValueError):
        initializer(0, 64, np.random.default_rng(42))
