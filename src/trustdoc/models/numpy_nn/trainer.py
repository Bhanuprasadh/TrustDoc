import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from trustdoc.models.numpy_nn.losses import cross_entropy
from trustdoc.models.numpy_nn.mlp import NumpyMLP
from trustdoc.models.numpy_nn.optimizers import SGD


def evaluate(
    model: NumpyMLP,
    x: np.ndarray,
    y: np.ndarray,
) -> dict[str, float]:
    logits = model.forward(x)
    predictions = np.argmax(logits, axis=1)

    return {
        "loss": cross_entropy(logits, y),
        "accuracy": float(accuracy_score(y, predictions)),
        "macro_f1": float(
            f1_score(
                y,
                predictions,
                labels=np.arange(model.output_dim),
                average="macro",
                zero_division=0,
            )
        ),
    }


def train(
    model: NumpyMLP,
    optimizer: SGD,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 100,
    batch_size: int = 64,
    seed: int = 42,
    verbose: bool = True,
) -> tuple[list[dict], int]:

    if epochs <= 0 or batch_size <= 0:
        raise ValueError("Epochs and batch size must be positive")

    if len(x_train) != len(y_train) or len(x_train) == 0:
        raise ValueError("Invalid training dataset")

    if len(x_val) != len(y_val) or len(x_val) == 0:
        raise ValueError("Invalid validation dataset")

    rng = np.random.default_rng(seed)

    history = []
    best_f1 = -np.inf
    best_epoch = 0
    best_params = {}

    for epoch in range(1, epochs + 1):
        indices = rng.permutation(len(x_train))

        for start in range(0, len(indices), batch_size):
            batch = indices[start : start + batch_size]

            x_batch = x_train[batch]
            y_batch = y_train[batch]

            model.forward(x_batch)
            gradients = model.backward(y_batch)

            optimizer.step(model.params, gradients)

        train_metrics = evaluate(model, x_train, y_train)

        val_metrics = evaluate(model, x_val, y_val)

        record = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "train_macro_f1": train_metrics["macro_f1"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
        }

        history.append(record)

        if val_metrics["macro_f1"] > best_f1:
            best_f1 = val_metrics["macro_f1"]
            best_epoch = epoch

            best_params = {name: value.copy() for name, value in model.params.items()}

        if verbose and (epoch == 1 or epoch % 10 == 0):
            print(
                f"Epoch {epoch:03d}/{epochs} | "
                f"Train loss: {record['train_loss']:.4f} | "
                f"Val loss: {record['val_loss']:.4f} | "
                f"Val F1: {record['val_macro_f1']:.4f}"
            )

    # Restore the best validation checkpoint.
    model.params = best_params
    model.cache.clear()

    return history, best_epoch
