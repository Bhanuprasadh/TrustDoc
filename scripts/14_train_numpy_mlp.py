import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import accuracy_score, f1_score

from trustdoc.models.numpy_nn.mlp import NumpyMLP
from trustdoc.models.numpy_nn.optimizers import SGD
from trustdoc.models.numpy_nn.trainer import evaluate, train

CONFIG = Path("configs/experiments/numpy_mlp_baseline.yaml")


def main():
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))

    root = Path(config["dataset"]["path"])
    output = Path(config["output"]["directory"])

    output.mkdir(parents=True, exist_ok=True)

    with np.load(root / "train_scaled.npz") as data:
        x_train = data["X"]
        y_train = data["y"]

    with np.load(root / "validation_scaled.npz") as data:
        x_val = data["X"]
        y_val = data["y"]

    model = NumpyMLP(**config["model"])

    settings = config["training"]

    optimizer = SGD(learning_rate=settings["learning_rate"])

    # Majority class determined using training labels only.
    majority_class = int(np.argmax(np.bincount(y_train)))

    baseline_predictions = np.full_like(y_val, majority_class)

    baseline = {
        "accuracy": float(accuracy_score(y_val, baseline_predictions)),
        "macro_f1": float(
            f1_score(
                y_val,
                baseline_predictions,
                labels=np.arange(model.output_dim),
                average="macro",
                zero_division=0,
            )
        ),
    }

    initial_metrics = evaluate(model, x_val, y_val)

    print("===== TRAINING CONFIGURATION =====")
    print(f"Experiment: {config['experiment_id']}")
    print(f"Training samples: {len(y_train)}")
    print(f"Validation samples: {len(y_val)}")
    print(f"Parameters: {model.count_parameters()}")
    print(f"Learning rate: {optimizer.learning_rate}")

    print("\n===== TRAINING =====")

    start = perf_counter()

    history, best_epoch = train(
        model,
        optimizer,
        x_train,
        y_train,
        x_val,
        y_val,
        epochs=settings["epochs"],
        batch_size=settings["batch_size"],
        seed=settings["seed"],
    )

    runtime = perf_counter() - start

    final_metrics = evaluate(model, x_val, y_val)

    results = {
        "experiment_id": config["experiment_id"],
        "parameters": model.count_parameters(),
        "training_samples": len(y_train),
        "validation_samples": len(y_val),
        "best_epoch": best_epoch,
        "optimizer_steps": optimizer.steps,
        "runtime_seconds": runtime,
        "majority_baseline": baseline,
        "initial_validation": initial_metrics,
        "best_validation": final_metrics,
        "config": config,
    }

    pd.DataFrame(history).to_csv(
        output / "history.csv",
        index=False,
    )

    np.savez_compressed(
        output / "best_model.npz",
        **model.params,
    )

    (output / "results.json").write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    print("\n===== MAJORITY CLASS BASELINE =====")
    print(f"Accuracy: {baseline['accuracy']:.4%}")
    print(f"Macro F1: {baseline['macro_f1']:.6f}")

    print("\n===== BEST NUMPY MLP =====")
    print(f"Best epoch: {best_epoch}")
    print(f"Validation loss: {final_metrics['loss']:.6f}")
    print(f"Accuracy: {final_metrics['accuracy']:.4%}")
    print(f"Macro F1: {final_metrics['macro_f1']:.6f}")
    print(f"Optimizer steps: {optimizer.steps}")
    print(f"Training runtime: {runtime:.4f} seconds")

    print(f"\nExperiment saved: {output}")


if __name__ == "__main__":
    main()
