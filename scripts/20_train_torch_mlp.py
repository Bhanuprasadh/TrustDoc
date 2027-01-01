import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
import yaml

from trustdoc.models.numpy_nn.mlp import NumpyMLP
from trustdoc.models.torch_nn.conversion import (
    export_numpy_parameters,
    load_numpy_parameters,
)
from trustdoc.models.torch_nn.losses import balanced_class_weights
from trustdoc.models.torch_nn.mlp import TorchMLP
from trustdoc.models.torch_nn.trainer import evaluate, train

CONFIG = Path("configs/experiments/torch_mlp_baseline.yaml")


def load_data(path, device):
    with np.load(path) as data:
        x = torch.from_numpy(data["X"]).float()
        y = torch.from_numpy(data["y"]).long()

    return x.to(device), y.to(device)


def main():
    parser = argparse.ArgumentParser(description="Train a PyTorch MLP on FUNSD.")

    parser.add_argument(
        "--config",
        type=Path,
        default=CONFIG,
    )

    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))

    settings = config["training"]
    root = Path(config["dataset"]["path"])
    output = Path(config["output"]["directory"])

    output.mkdir(parents=True, exist_ok=True)

    # Reproducibility
    torch.manual_seed(settings["seed"])
    torch.set_num_threads(settings["cpu_threads"])
    torch.use_deterministic_algorithms(True)

    device = torch.device(settings["device"])

    # Load training and validation data
    x_train, y_train = load_data(
        root / "train_scaled.npz",
        device,
    )

    x_val, y_val = load_data(
        root / "validation_scaled.npz",
        device,
    )

    # Configure class weighting
    weighting = settings.get("class_weighting", "none")

    if weighting == "balanced":
        class_weights = balanced_class_weights(
            y_train,
            config["model"]["output_dim"],
        )

    elif weighting == "none":
        class_weights = None

    else:
        raise ValueError(f"Unknown class weighting: {weighting}")

    # Initialize PyTorch model
    model = TorchMLP(**config["model"])

    # Transfer identical NumPy initialization
    numpy_model = NumpyMLP(**config["model"])

    load_numpy_parameters(numpy_model, model)

    model = model.to(device)

    # Configure optimizer
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=settings["learning_rate"],
    )

    # Evaluate before training
    initial_metrics = evaluate(model, x_val, y_val)

    print("===== TRAINING CONFIGURATION =====")
    print(f"Experiment: {config['experiment_id']}")
    print(f"Configuration: {args.config}")
    print(f"Device: {device}")
    print(f"Training samples: {len(x_train)}")
    print(f"Validation samples: {len(x_val)}")
    print(f"Parameters: {model.count_parameters()}")
    print(f"Learning rate: {settings['learning_rate']}")
    print(f"Batch size: {settings['batch_size']}")
    print(f"Epochs: {settings['epochs']}")
    print(f"Seed: {settings['seed']}")
    print("Initialization: NumPy parameter transfer")
    print(f"Class weighting: {weighting}")

    if class_weights is not None:
        print(f"Class weights: {class_weights.tolist()}")

    print("\n===== INITIAL VALIDATION =====")

    print(f"Loss: {initial_metrics['loss']:.6f}")
    print(f"Accuracy: {initial_metrics['accuracy']:.4%}")
    print(f"Macro F1: {initial_metrics['macro_f1']:.6f}")

    # Train model
    print("\n===== TRAINING =====")

    start = perf_counter()

    history, best_epoch, steps = train(
        model,
        optimizer,
        x_train,
        y_train,
        x_val,
        y_val,
        epochs=settings["epochs"],
        batch_size=settings["batch_size"],
        seed=settings["seed"],
        class_weights=class_weights,
    )

    runtime = perf_counter() - start

    # Evaluate restored best checkpoint
    final_metrics = evaluate(model, x_val, y_val)

    # Record experimental results
    results = {
        "experiment_id": config["experiment_id"],
        "framework": "PyTorch",
        "framework_version": str(torch.__version__),
        "device": str(device),
        "parameters": model.count_parameters(),
        "training_samples": len(x_train),
        "validation_samples": len(x_val),
        "class_weighting": weighting,
        "class_weights": (
            class_weights.cpu().tolist() if class_weights is not None else None
        ),
        "best_epoch": best_epoch,
        "optimizer_steps": steps,
        "runtime_seconds": runtime,
        "initial_validation": initial_metrics,
        "best_validation": final_metrics,
        "config": config,
    }

    # Save training history
    pd.DataFrame(history).to_csv(
        output / "history.csv",
        index=False,
    )

    # Save native PyTorch checkpoint
    torch.save(
        model.state_dict(),
        output / "best_model.pt",
    )

    # Save NumPy-compatible checkpoint
    np.savez_compressed(
        output / "best_model.npz",
        **export_numpy_parameters(model),
    )

    # Save experiment results
    (output / "results.json").write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    print("\n===== BEST PYTORCH MLP =====")
    print(f"Experiment: {config['experiment_id']}")
    print(f"Class weighting: {weighting}")
    print(f"Best epoch: {best_epoch}")
    print(f"Validation loss: {final_metrics['loss']:.6f}")
    print(f"Accuracy: {final_metrics['accuracy']:.4%}")
    print(f"Macro F1: {final_metrics['macro_f1']:.6f}")
    print(f"Optimizer steps: {steps}")
    print(f"Training runtime: {runtime:.4f} seconds")

    print(f"\nExperiment saved: {output}")


if __name__ == "__main__":
    main()
