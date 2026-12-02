import numpy as np


def relu(x: np.ndarray) -> np.ndarray:
    """Apply the ReLU activation function."""
    return np.maximum(0, x)


def relu_derivative(x: np.ndarray) -> np.ndarray:
    """Calculate the derivative of ReLU."""
    return (x > 0).astype(x.dtype)


def softmax(logits: np.ndarray) -> np.ndarray:
    """Compute numerically stable softmax."""
    shifted = logits - np.max(logits, axis=-1, keepdims=True)

    exponentials = np.exp(shifted)

    return exponentials / np.sum(
        exponentials,
        axis=-1,
        keepdims=True,
    )
