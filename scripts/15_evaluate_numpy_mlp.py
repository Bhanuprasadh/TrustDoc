import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import classification_report

from trustdoc.evaluation import (
    FUNSD_LABELS,
    build_prediction_frame,
    compute_classification_metrics,
    plot_learning_curves,
    save_classification_artifacts,
)
from trustdoc.models.numpy_nn.losses import cross_entropy
from trustdoc.models.numpy_nn.mlp import NumpyMLP

CONFIG = Path("configs/experiments/numpy_mlp_baseline.yaml")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    root = Path(config["dataset"]["path"])
    output = Path(config["output"]["directory"])
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    with np.load(root / "validation_scaled.npz") as data:
        x = data["X"]
        y = data["y"]
        document_ids = data["document_ids"]
        entity_ids = data["entity_ids"]

    model = NumpyMLP(**config["model"])
    with np.load(output / "best_model.npz") as checkpoint:
        if set(checkpoint.files) != set(model.params):
            raise ValueError("Checkpoint keys do not match")
        for name, parameter in model.params.items():
            weights = checkpoint[name]
            if weights.shape != parameter.shape:
                raise ValueError(f"Checkpoint shape mismatch: {name}")
            if not np.isfinite(weights).all():
                raise ValueError(f"Invalid checkpoint values: {name}")
            model.params[name] = weights.copy()

    logits = model.forward(x)
    probabilities = model.predict_proba(x)

    metrics, report, matrix = compute_classification_metrics(
        y,
        probabilities,
        labels=FUNSD_LABELS,
        parameters=model.count_parameters(),
        loss_override=cross_entropy(logits, y),
    )

    print("===== VALIDATION METRICS =====")
    print(json.dumps(metrics.model_dump(exclude_none=True), indent=2))
    print("\n===== CLASSIFICATION REPORT =====")
    print(
        classification_report(
            y,
            probabilities.argmax(axis=1),
            labels=np.arange(len(FUNSD_LABELS)),
            target_names=list(FUNSD_LABELS),
            digits=4,
            zero_division=0,
        )
    )

    previous = json.loads((output / "results.json").read_text(encoding="utf-8"))
    metric_dict = metrics.model_dump()
    for key in ("loss", "accuracy", "macro_f1"):
        assert np.isclose(
            metric_dict[key],
            previous["best_validation"][key],
            atol=1e-6,
        ), f"Checkpoint metric mismatch: {key}"

    predictions = build_prediction_frame(
        y,
        probabilities,
        labels=FUNSD_LABELS,
        document_ids=document_ids,
        entity_ids=entity_ids,
    )

    save_classification_artifacts(
        output,
        metrics,
        report,
        matrix,
        predictions,
        FUNSD_LABELS,
        confusion_title="NumPy MLP — Validation Confusion Matrix",
    )

    history = pd.read_csv(output / "history.csv")
    plot_learning_curves(
        history,
        previous["best_epoch"],
        figures,
        title_prefix="NumPy MLP",
    )

    print("===== CONFUSION MATRIX =====")
    print(matrix)
    errors = predictions.loc[~predictions["correct"]]
    print("\n===== ERROR ANALYSIS =====")
    print(f"Correct predictions: {int(predictions['correct'].sum())}")
    print(f"Incorrect predictions: {len(errors)}")
    print(
        "Incorrect predictions with confidence >= 0.9:",
        int((errors["confidence"] >= 0.9).sum()),
    )
    print("\nCheckpoint verification passed.")
    print(f"Evaluation artifacts saved: {output}")


if __name__ == "__main__":
    main()
