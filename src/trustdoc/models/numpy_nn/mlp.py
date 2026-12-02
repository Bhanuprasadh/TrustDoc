import numpy as np

from trustdoc.models.numpy_nn.activations import (
    relu,
    relu_derivative,
    softmax,
)
from trustdoc.models.numpy_nn.initialization import (
    he_initialization,
    xavier_initialization,
)
from trustdoc.models.numpy_nn.losses import (
    cross_entropy_gradient,
)


class NumpyMLP:
    """Fully connected neural network implemented using NumPy."""

    def __init__(
        self,
        input_dim: int = 20,
        hidden_dim1: int = 64,
        hidden_dim2: int = 32,
        output_dim: int = 4,
        seed: int = 42,
    ):
        self.input_dim = input_dim
        self.hidden_dim1 = hidden_dim1
        self.hidden_dim2 = hidden_dim2
        self.output_dim = output_dim

        rng = np.random.default_rng(seed)

        self.params = {
            "W1": he_initialization(input_dim, hidden_dim1, rng),
            "b1": np.zeros(hidden_dim1, dtype=np.float32),
            "W2": he_initialization(hidden_dim1, hidden_dim2, rng),
            "b2": np.zeros(hidden_dim2, dtype=np.float32),
            "W3": xavier_initialization(hidden_dim2, output_dim, rng),
            "b3": np.zeros(output_dim, dtype=np.float32),
        }

        self.cache: dict[str, np.ndarray] = {}

    def forward(
        self,
        x: np.ndarray,
    ) -> np.ndarray:
        """Perform forward propagation and return logits."""

        if x.ndim != 2:
            raise ValueError("Input must be a 2D matrix")

        if x.shape[1] != self.input_dim:
            raise ValueError("Incorrect input dimension")

        z1 = x @ self.params["W1"] + self.params["b1"]
        a1 = relu(z1)

        z2 = a1 @ self.params["W2"] + self.params["b2"]
        a2 = relu(z2)

        z3 = a2 @ self.params["W3"] + self.params["b3"]

        self.cache = {
            "X": x,
            "Z1": z1,
            "A1": a1,
            "Z2": z2,
            "A2": a2,
            "Z3": z3,
        }

        return z3

    def backward(
        self,
        targets: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Calculate gradients using manual backpropagation."""

        if not self.cache:
            raise RuntimeError("Forward propagation must run first")

        x = self.cache["X"]
        z1 = self.cache["Z1"]
        a1 = self.cache["A1"]
        z2 = self.cache["Z2"]
        a2 = self.cache["A2"]
        z3 = self.cache["Z3"]

        if targets.ndim != 1:
            raise ValueError("Targets must be one-dimensional")

        if len(targets) != len(x) or len(targets) == 0:
            raise ValueError("Invalid target batch size")

        if not np.issubdtype(targets.dtype, np.integer):
            raise ValueError("Targets must be integers")

        if np.any(targets < 0) or np.any(targets >= self.output_dim):
            raise ValueError("Invalid class index")

        # Output layer
        dz3 = cross_entropy_gradient(z3, targets)

        dw3 = a2.T @ dz3
        db3 = np.sum(dz3, axis=0)

        # Second hidden layer
        da2 = dz3 @ self.params["W3"].T
        dz2 = da2 * relu_derivative(z2)

        dw2 = a1.T @ dz2
        db2 = np.sum(dz2, axis=0)

        # First hidden layer
        da1 = dz2 @ self.params["W2"].T
        dz1 = da1 * relu_derivative(z1)

        dw1 = x.T @ dz1
        db1 = np.sum(dz1, axis=0)

        return {
            "W1": dw1,
            "b1": db1,
            "W2": dw2,
            "b2": db2,
            "W3": dw3,
            "b3": db3,
        }

    def predict_proba(
        self,
        x: np.ndarray,
    ) -> np.ndarray:
        """Return class probabilities."""
        return softmax(self.forward(x))

    def predict(
        self,
        x: np.ndarray,
    ) -> np.ndarray:
        """Return predicted class indices."""
        return np.argmax(
            self.forward(x),
            axis=1,
        )

    def count_parameters(self) -> int:
        """Return total trainable parameters."""
        return sum(parameter.size for parameter in self.params.values())
