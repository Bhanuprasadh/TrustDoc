from copy import deepcopy

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.nn import functional as F

from trustdoc.models.torch_nn.mlp import TorchMLP


@torch.no_grad()
def evaluate(
    model: TorchMLP,
    x: torch.Tensor,
    y: torch.Tensor,
) -> dict[str, float]:
    model.eval()

    logits = model(x)
    loss = F.cross_entropy(logits, y)

    predictions = logits.argmax(dim=1).cpu().numpy()
    targets = y.cpu().numpy()

    return {
        "loss": loss.item(),
        "accuracy": float(accuracy_score(targets, predictions)),
        "macro_f1": float(
            f1_score(
                targets,
                predictions,
                labels=np.arange(model.output_dim),
                average="macro",
                zero_division=0,
            )
        ),
    }


def train(
    model: TorchMLP,
    optimizer: torch.optim.Optimizer,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    epochs: int = 100,
    batch_size: int = 64,
    seed: int = 42,
    verbose: bool = True,
    class_weights: torch.Tensor | None = None,
) -> tuple[list[dict], int, int]:
    if epochs <= 0 or batch_size <= 0:
        raise ValueError("Invalid training configuration")

    if len(x_train) == 0 or len(x_train) != len(y_train):
        raise ValueError("Invalid training data")

    if len(x_val) == 0 or len(x_val) != len(y_val):
        raise ValueError("Invalid validation data")

    rng = np.random.default_rng(seed)

    history = []
    best_f1 = -float("inf")
    best_epoch = 0
    best_state = None
    optimizer_steps = 0

    for epoch in range(1, epochs + 1):
        model.train()

        indices = rng.permutation(len(x_train))

        for start in range(0, len(indices), batch_size):
            batch_indices = indices[start : start + batch_size]

            batch = torch.as_tensor(
                batch_indices,
                device=x_train.device,
            )

            x_batch = x_train[batch]
            y_batch = y_train[batch]

            optimizer.zero_grad(set_to_none=True)

            logits = model(x_batch)
            loss = F.cross_entropy(
                logits,
                y_batch,
                weight=class_weights,
            )

            if not torch.isfinite(loss).item():
                raise FloatingPointError("Non-finite loss")

            loss.backward()
            optimizer.step()

            optimizer_steps += 1

        train_metrics = evaluate(model, x_train, y_train)
        val_metrics = evaluate(model, x_val, y_val)

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_metrics["loss"],
                "train_accuracy": train_metrics["accuracy"],
                "train_macro_f1": train_metrics["macro_f1"],
                "val_loss": val_metrics["loss"],
                "val_accuracy": val_metrics["accuracy"],
                "val_macro_f1": val_metrics["macro_f1"],
            }
        )

        if val_metrics["macro_f1"] > best_f1:
            best_f1 = val_metrics["macro_f1"]
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())

        if verbose and (epoch == 1 or epoch % 10 == 0):
            print(
                f"Epoch {epoch:03d}/{epochs} | "
                f"Train loss: {train_metrics['loss']:.4f} | "
                f"Val loss: {val_metrics['loss']:.4f} | "
                f"Val F1: {val_metrics['macro_f1']:.4f}"
            )

    if best_state is None:
        raise RuntimeError("No valid checkpoint")

    model.load_state_dict(best_state)
    model.eval()

    return history, best_epoch, optimizer_steps
