import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)

from trustdoc.models.classical.baselines import (
    build_logistic_regression,
    build_random_forest,
)

CONFIG = Path("configs/experiments/classical_baselines.yaml")

LABELS = ["header", "question", "answer", "other"]


def run_experiment(
    model,
    experiment_id,
    train,
    validation,
    output,
):
    output = output / experiment_id
    output.mkdir(parents=True, exist_ok=True)

    x_train, y_train = train["X"], train["y"]
    x_val, y_val = validation["X"], validation["y"]

    start = perf_counter()

    model.fit(x_train, y_train)

    runtime = perf_counter() - start

    np.testing.assert_array_equal(
        model.classes_,
        np.arange(len(LABELS)),
    )

    probabilities = model.predict_proba(x_val)
    predictions = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)

    correct = predictions == y_val

    metrics = {
        "experiment_id": experiment_id,
        "model": type(model).__name__,
        "training_samples": len(x_train),
        "validation_samples": len(x_val),
        "accuracy": float(accuracy_score(y_val, predictions)),
        "macro_f1": float(
            f1_score(
                y_val,
                predictions,
                labels=np.arange(len(LABELS)),
                average="macro",
                zero_division=0,
            )
        ),
        "weighted_f1": float(
            f1_score(
                y_val,
                predictions,
                average="weighted",
                zero_division=0,
            )
        ),
        "loss": float(
            log_loss(
                y_val,
                probabilities,
                labels=np.arange(len(LABELS)),
            )
        ),
        "runtime_seconds": runtime,
        "model_settings": model.get_params(),
    }

    report = classification_report(
        y_val,
        predictions,
        labels=np.arange(len(LABELS)),
        target_names=LABELS,
        output_dict=True,
        zero_division=0,
    )

    pd.DataFrame(report).T.to_csv(output / "classification_report.csv")

    matrix = confusion_matrix(
        y_val,
        predictions,
        labels=np.arange(len(LABELS)),
    )

    pd.DataFrame(
        matrix,
        index=LABELS,
        columns=LABELS,
    ).to_csv(output / "confusion_matrix.csv")

    records = pd.DataFrame(
        {
            "document_id": validation["document_ids"],
            "entity_id": validation["entity_ids"],
            "actual_class": np.array(LABELS)[y_val],
            "predicted_class": np.array(LABELS)[predictions],
            "confidence": confidence,
            "correct": correct,
        }
    )

    for index, label in enumerate(LABELS):
        records[f"probability_{label}"] = probabilities[:, index]

    records.to_csv(
        output / "validation_predictions.csv",
        index=False,
    )

    records.loc[~correct].sort_values(
        "confidence",
        ascending=False,
    ).to_csv(
        output / "validation_errors.csv",
        index=False,
    )

    joblib.dump(model, output / "best_model.joblib")

    metrics["checkpoint_bytes"] = (output / "best_model.joblib").stat().st_size

    (output / "results.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )

    (output / "figures").mkdir(exist_ok=True)

    print(f"\n===== {experiment_id} =====")
    print(json.dumps(metrics, indent=2))

    print(
        classification_report(
            y_val,
            predictions,
            labels=np.arange(len(LABELS)),
            target_names=LABELS,
            zero_division=0,
            digits=4,
        )
    )


def main():
    config = yaml.safe_load(CONFIG.read_text())

    root = Path(config["dataset"]["path"])
    output = Path(config["output"]["directory"])
    seed = config["seed"]

    with (
        np.load(root / "train_scaled.npz") as train,
        np.load(root / "validation_scaled.npz") as validation,
    ):
        settings = config["models"]["logistic_regression"]

        model = build_logistic_regression(
            seed=seed,
            max_iter=settings["max_iter"],
            c=settings["c"],
        )

        run_experiment(
            model,
            settings["experiment_id"],
            train,
            validation,
            output,
        )

        settings = config["models"]["random_forest"]

        model = build_random_forest(
            seed=seed,
            n_estimators=settings["n_estimators"],
            max_depth=settings["max_depth"],
        )

        run_experiment(
            model,
            settings["experiment_id"],
            train,
            validation,
            output,
        )


if __name__ == "__main__":
    main()
