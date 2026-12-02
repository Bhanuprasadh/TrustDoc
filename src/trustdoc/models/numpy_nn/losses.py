import numpy as np

from trustdoc.models.numpy_nn.activations import softmax


def cross_entropy(
    logits: np.ndarray,
    targets: np.ndarray,
) -> float:
    """Compute stable mean cross-entropy from logits."""
    shifted = logits - np.max(logits, axis=1, keepdims=True)

    log_sum_exp = np.log(np.sum(np.exp(shifted), axis=1))

    correct_logits = shifted[np.arange(len(targets)), targets]

    losses = log_sum_exp - correct_logits

    return float(np.mean(losses))


def cross_entropy_gradient(
    logits: np.ndarray,
    targets: np.ndarray,
) -> np.ndarray:
    """Compute cross-entropy gradient with respect to logits."""
    probabilities = softmax(logits)

    probabilities[np.arange(len(targets)), targets] -= 1

    return probabilities / len(targets)
