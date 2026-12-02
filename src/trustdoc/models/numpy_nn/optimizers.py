import numpy as np


class SGD:
    """Stochastic gradient descent optimizer."""

    def __init__(self, learning_rate: float = 0.01):
        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("Learning rate must be finite and positive")

        self.learning_rate = learning_rate
        self.steps = 0

    def step(
        self,
        params: dict[str, np.ndarray],
        gradients: dict[str, np.ndarray],
    ) -> None:
        if set(params) != set(gradients):
            raise ValueError("Parameter and gradient keys differ")

        # Validate all gradients before updating any parameters.
        for name, parameter in params.items():
            gradient = gradients[name]

            if parameter.shape != gradient.shape:
                raise ValueError(f"Shape mismatch: {name}")

            if not np.isfinite(gradient).all():
                raise ValueError(f"Non-finite gradient: {name}")

        for name, parameter in params.items():
            parameter -= self.learning_rate * gradients[name]

        self.steps += 1
