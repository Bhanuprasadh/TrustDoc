import numpy as np
import torch

from trustdoc.models.numpy_nn.mlp import NumpyMLP
from trustdoc.models.torch_nn.mlp import TorchMLP


@torch.no_grad()
def load_numpy_parameters(
    source: NumpyMLP,
    target: TorchMLP,
) -> None:
    layers = (target.fc1, target.fc2, target.fc3)

    for index, layer in enumerate(layers, start=1):
        weights = torch.from_numpy(source.params[f"W{index}"].T.copy())

        bias = torch.from_numpy(source.params[f"b{index}"].copy())

        if weights.shape != layer.weight.shape:
            raise ValueError("Weight shape mismatch")

        if bias.shape != layer.bias.shape:
            raise ValueError("Bias shape mismatch")

        layer.weight.copy_(weights)
        layer.bias.copy_(bias)


def export_numpy_parameters(
    model: TorchMLP,
) -> dict[str, np.ndarray]:
    params = {}

    layers = (model.fc1, model.fc2, model.fc3)

    for index, layer in enumerate(layers, start=1):
        params[f"W{index}"] = layer.weight.detach().cpu().numpy().T.copy()

        params[f"b{index}"] = layer.bias.detach().cpu().numpy().copy()

    return params
