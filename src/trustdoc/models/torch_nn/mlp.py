import torch
from torch import nn


class TorchMLP(nn.Module):
    """PyTorch equivalent of the NumPy MLP."""

    def __init__(
        self,
        input_dim: int = 20,
        hidden_dim1: int = 64,
        hidden_dim2: int = 32,
        output_dim: int = 4,
        seed: int = 42,
    ):
        super().__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim

        self.fc1 = nn.Linear(input_dim, hidden_dim1)
        self.fc2 = nn.Linear(hidden_dim1, hidden_dim2)
        self.fc3 = nn.Linear(hidden_dim2, output_dim)

        self.relu = nn.ReLU()

        self.initialize_weights(seed)

    def initialize_weights(self, seed: int) -> None:
        generator = torch.Generator().manual_seed(seed)

        nn.init.kaiming_normal_(
            self.fc1.weight,
            nonlinearity="relu",
            generator=generator,
        )

        nn.init.kaiming_normal_(
            self.fc2.weight,
            nonlinearity="relu",
            generator=generator,
        )

        nn.init.xavier_normal_(
            self.fc3.weight,
            generator=generator,
        )

        for layer in (self.fc1, self.fc2, self.fc3):
            nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 2 or x.shape[1] != self.input_dim:
            raise ValueError("Invalid input shape")

        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))

        return self.fc3(x)

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.forward(x), dim=1)

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x).argmax(dim=1)

    def count_parameters(self) -> int:
        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )
