from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from trustdoc.models.numpy_nn.losses import cross_entropy
from trustdoc.models.numpy_nn.mlp import NumpyMLP
from trustdoc.models.numpy_nn.optimizers import SGD
from trustdoc.models.torch_nn.conversion import (
    export_numpy_parameters,
    load_numpy_parameters,
)
from trustdoc.models.torch_nn.mlp import TorchMLP

DATA = Path("data/processed/funsd/train_scaled.npz")


def compare(name, expected, actual):
    error = np.max(np.abs(expected - actual))

    np.testing.assert_allclose(
        expected,
        actual,
        atol=1e-6,
        rtol=1e-5,
    )

    print(f"{name}: max_abs_error={error:.10e} [PASS]")


def main():
    torch.set_num_threads(1)

    with np.load(DATA) as data:
        x = data["X"][:64]
        y = data["y"][:64]

    x_tensor = torch.from_numpy(x)
    y_tensor = torch.from_numpy(y).long()

    numpy_model = NumpyMLP(seed=42)
    torch_model = TorchMLP(seed=42)

    load_numpy_parameters(numpy_model, torch_model)

    print("===== MODEL CONFIGURATION =====")
    print(f"Batch size: {len(x)}")
    print(f"NumPy parameters: {numpy_model.count_parameters()}")
    print(f"PyTorch parameters: {torch_model.count_parameters()}")

    print("\n===== FORWARD EQUIVALENCE =====")

    numpy_logits = numpy_model.forward(x)
    torch_logits = torch_model(x_tensor)

    compare(
        "Logits",
        numpy_logits,
        torch_logits.detach().numpy(),
    )

    compare(
        "Probabilities",
        numpy_model.predict_proba(x),
        torch.softmax(torch_logits.detach(), dim=1).numpy(),
    )

    print("\n===== LOSS EQUIVALENCE =====")

    numpy_loss = cross_entropy(numpy_logits, y)
    torch_loss = F.cross_entropy(torch_logits, y_tensor)

    print(f"NumPy loss: {numpy_loss:.8f}")
    print(f"PyTorch loss: {torch_loss.item():.8f}")

    compare(
        "Loss",
        np.array(numpy_loss),
        np.array(torch_loss.item()),
    )

    print("\n===== GRADIENT EQUIVALENCE =====")

    numpy_gradients = numpy_model.backward(y)

    torch_loss.backward()

    layers = (
        torch_model.fc1,
        torch_model.fc2,
        torch_model.fc3,
    )

    for index, layer in enumerate(layers, start=1):
        compare(
            f"W{index}",
            numpy_gradients[f"W{index}"],
            layer.weight.grad.numpy().T,
        )

        compare(
            f"b{index}",
            numpy_gradients[f"b{index}"],
            layer.bias.grad.numpy(),
        )

    print("\n===== SGD UPDATE EQUIVALENCE =====")

    SGD(0.01).step(
        numpy_model.params,
        numpy_gradients,
    )

    optimizer = torch.optim.SGD(
        torch_model.parameters(),
        lr=0.01,
    )

    optimizer.step()

    exported = export_numpy_parameters(torch_model)

    for name, value in numpy_model.params.items():
        compare(name, value, exported[name])

    print("\n===== POST-UPDATE LOSS =====")

    updated_numpy = cross_entropy(numpy_model.forward(x), y)

    updated_torch = F.cross_entropy(torch_model(x_tensor), y_tensor).item()

    print(f"NumPy: {updated_numpy:.8f}")
    print(f"PyTorch: {updated_torch:.8f}")

    compare(
        "Updated loss",
        np.array(updated_numpy),
        np.array(updated_torch),
    )

    assert updated_numpy < numpy_loss

    print("\nFramework equivalence verification passed.")


if __name__ == "__main__":
    main()
