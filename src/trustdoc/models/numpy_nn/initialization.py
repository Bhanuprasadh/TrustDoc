import numpy as np


def he_initialization(
    fan_in: int,
    fan_out: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Initialize weights for ReLU layers."""
    if fan_in <= 0 or fan_out <= 0:
        raise ValueError("Layer dimensions must be positive")

    std = np.sqrt(2.0 / fan_in)

    return rng.normal(
        0.0,
        std,
        size=(fan_in, fan_out),
    ).astype(np.float32)


def xavier_initialization(
    fan_in: int,
    fan_out: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Initialize weights using Xavier normal initialization."""
    if fan_in <= 0 or fan_out <= 0:
        raise ValueError("Layer dimensions must be positive")

    std = np.sqrt(2.0 / (fan_in + fan_out))

    return rng.normal(
        0.0,
        std,
        size=(fan_in, fan_out),
    ).astype(np.float32)
