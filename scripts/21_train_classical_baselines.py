import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import yaml
from sklearn.metrics import classification_report

from trustdoc.evaluation import (
    FUNSD_LABELS,
    build_prediction_frame,
    compute_classification_metrics,
    compute_reliability_summary,
    save_classification_artifacts,
    save_reliability_artifacts,
)
from trustdoc.models.classical.baselines import (
    build_logistic_regression,
    build_random_forest,
)

CONFIG = Path("configs/experiments/classical_baselines.yaml")


def run_experiment(
    model,
    experiment_id: str,
    train,
    validation,
    output: Path,
) -> None:
    experiment_dir = output / experiment_id
    experiment_dir.mkdir(parents=True, exist_ok=True)

    x_train, y_train = train["X"], train["y"]
    x_val, y_val = validation["X"], validation["y"]

    start = perf_counter()
    model.fit(x_train, y_train)
    runtime = perf_counter() - start

    np.testing.assert_array_equal(model.classes_, np.arange(len(FUNSD_LABELS)))
    probabilities = model.predict_proba(x_val)

    cls_metrics, report, matrix = compute_classification_metrics(
        y_val,
        probabilities,
        labels=FUNSD_LABELS,
    )
    predictions = build_prediction_frame(
        y_val,
        probabilities,
        labels=FUNSD_LABELS,
        document_ids=validation["document_ids"],
        entity_ids=validation["entity_ids"],
    )
    save_classification_artifacts(
        experiment_dir,
        cls_metrics,
        report,
        matrix,
        predictions,
        FUNSD_LABELS,
        write_evaluation_json=False,
        generate_plots=False,
    )

    rel_metrics, calibration_bins, risk_coverage = compute_reliability_summary(
        y_val,
        probabilities,
    )
    save_reliability_artifacts(
        experiment_dir,
        rel_metrics,
        calibration_bins,
        risk_coverage,
        generate_plots=True,
    )

    checkpoint = experiment_dir / "best_model.joblib"
    joblib.dump(model, checkpoint)

    metrics = {
        "experiment_id": experiment_id,
        "model": type(model).__name__,
        "training_samples": len(x_train),
        "validation_samples": len(x_val),
        "accuracy": cls_metrics.accuracy,
        "macro_f1": cls_metrics.macro_f1,
        "weighted_f1": cls_metrics.weighted_f1,
        "loss": cls_metrics.loss,
        "runtime_seconds": runtime,
        "model_settings": model.get_params(),
        "checkpoint_bytes": checkpoint.stat().st_size,
    }

    (experiment_dir / "results.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )

    print(f"\n===== {experiment_id} =====")
    print(json.dumps(metrics, indent=2))
    print(
        classification_report(
            y_val,
            probabilities.argmax(axis=1),
            labels=np.arange(len(FUNSD_LABELS)),
            target_names=list(FUNSD_LABELS),
            zero_division=0,
            digits=4,
        )
    )


def main() -> None:
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    root = Path(config["dataset"]["path"])
    output = Path(config["output"]["directory"])
    seed = config["seed"]

    with (
        np.load(root / "train_scaled.npz") as train,
        np.load(root / "validation_scaled.npz") as validation,
    ):
        logreg_cfg = config["models"]["logistic_regression"]
        run_experiment(
            build_logistic_regression(
                seed=seed,
                max_iter=logreg_cfg["max_iter"],
                c=logreg_cfg["c"],
            ),
            logreg_cfg["experiment_id"],
            train,
            validation,
            output,
        )

        rf_cfg = config["models"]["random_forest"]
        run_experiment(
            build_random_forest(
                seed=seed,
                n_estimators=rf_cfg["n_estimators"],
                max_depth=rf_cfg["max_depth"],
            ),
            rf_cfg["experiment_id"],
            train,
            validation,
            output,
        )


if __name__ == "__main__":
    main()
