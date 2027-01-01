import numpy as np

from trustdoc.models.numpy_nn.losses import cross_entropy
from trustdoc.models.numpy_nn.mlp import NumpyMLP


def gradient_check(
    model: NumpyMLP,
    x: np.ndarray,
    y: np.ndarray,
    epsilon: float = 1e-5,
) -> dict[str, float]:
    """Compare analytical and numerical gradients."""

    original_params = model.params

    # Use float64 for accurate finite differences.
    model.params = {
        name: value.astype(np.float64) for name, value in original_params.items()
    }

    x = x.astype(np.float64)
    errors = {}

    try:
        model.forward(x)
        analytical = model.backward(y)

        for name, parameter in model.params.items():
            numerical = np.zeros_like(parameter)

            for index in np.ndindex(parameter.shape):
                original = parameter[index]

                parameter[index] = original + epsilon
                positive = cross_entropy(model.forward(x), y)

                parameter[index] = original - epsilon
                negative = cross_entropy(model.forward(x), y)

                parameter[index] = original

                numerical[index] = (positive - negative) / (2 * epsilon)

            difference = float(np.linalg.norm(analytical[name] - numerical))

            denominator = max(
                float(np.linalg.norm(analytical[name]) + np.linalg.norm(numerical)),
                1e-12,
            )

            errors[name] = difference / denominator

    finally:
        model.params = original_params
        model.cache.clear()

    return errors
