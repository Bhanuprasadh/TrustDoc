from pathlib import Path
from time import perf_counter

import numpy as np

from trustdoc.models.numpy_nn.gradient_check import (
    gradient_check,
)
from trustdoc.models.numpy_nn.losses import cross_entropy
from trustdoc.models.numpy_nn.mlp import NumpyMLP

ROOT = Path("data/processed/funsd")


def main():
    with np.load(ROOT / "train_scaled.npz") as data:
        x = data["X"][:8]
        y = data["y"][:8]

    model = NumpyMLP(seed=42)

    print("===== BACKPROPAGATION VERIFICATION =====")

    initial_loss = cross_entropy(model.forward(x), y)

    gradients = model.backward(y)

    for name, gradient in gradients.items():
        print(
            f"{name}: "
            f"shape={gradient.shape}, "
            f"norm={np.linalg.norm(gradient):.6f}, "
            f"finite={np.isfinite(gradient).all()}"
        )

    print("\n===== NUMERICAL GRADIENT CHECK =====")

    start = perf_counter()

    errors = gradient_check(model, x, y)

    elapsed = perf_counter() - start

    for name, error in errors.items():
        status = "PASS" if error < 1e-6 else "FAIL"

        print(f"{name}: relative_error={error:.10e} [{status}]")

    print(f"Runtime: {elapsed:.4f} seconds")

    assert all(error < 1e-6 for error in errors.values()), (
        "Numerical gradient verification failed"
    )

    # Verify a single gradient descent update.
    model.forward(x)
    gradients = model.backward(y)

    learning_rate = 0.01

    for name in model.params:
        model.params[name] -= learning_rate * gradients[name]

    updated_loss = cross_entropy(model.forward(x), y)

    print("\n===== SINGLE UPDATE VERIFICATION =====")
    print(f"Initial loss: {initial_loss:.6f}")
    print(f"Updated loss: {updated_loss:.6f}")
    print(f"Loss reduction: {initial_loss - updated_loss:.6f}")

    assert updated_loss < initial_loss

    print("\nBackpropagation verification passed.")


if __name__ == "__main__":
    main()
