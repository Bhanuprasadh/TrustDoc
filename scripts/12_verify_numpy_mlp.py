from pathlib import Path

import numpy as np

from trustdoc.models.numpy_nn.losses import cross_entropy
from trustdoc.models.numpy_nn.mlp import NumpyMLP

ROOT = Path("data/processed/funsd")


def main():
    with np.load(ROOT / "train_scaled.npz") as data:
        x = data["X"]
        y = data["y"]

    model = NumpyMLP(seed=42)

    logits = model.forward(x)
    probabilities = model.predict_proba(x)
    predictions = model.predict(x)

    loss = cross_entropy(logits, y)
    accuracy = np.mean(predictions == y)

    uniform_logits = np.zeros_like(logits)
    uniform_loss = cross_entropy(uniform_logits, y)

    print("===== NUMPY MLP VERIFICATION =====")
    print(f"Input shape: {x.shape}")
    print(f"Parameters: {model.count_parameters()}")
    print(f"Logits shape: {logits.shape}")
    print(f"Probability shape: {probabilities.shape}")
    print(f"Prediction shape: {predictions.shape}")
    print(f"Finite logits: {np.isfinite(logits).all()}")

    print("\n===== INITIAL MODEL METRICS =====")
    print(f"Uniform baseline loss: {uniform_loss:.6f}")
    print(f"Initial model loss: {loss:.6f}")
    print(f"Initial accuracy: {accuracy:.4%}")

    print("\n===== PREDICTION DISTRIBUTION =====")

    counts = np.bincount(predictions, minlength=4)

    for label, count in zip(
        ("header", "question", "answer", "other"),
        counts,
        strict=True,
    ):
        print(f"{label}: {count}")

    assert model.count_parameters() == 3556
    assert np.isfinite(logits).all()
    assert np.isfinite(probabilities).all()

    np.testing.assert_allclose(
        probabilities.sum(axis=1),
        1.0,
        atol=1e-6,
    )

    print("\nForward propagation verification passed.")


if __name__ == "__main__":
    main()
