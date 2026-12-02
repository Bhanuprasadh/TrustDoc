import csv
import json
import subprocess
from datetime import date
from pathlib import Path

OUTPUT = Path("artifacts/experiments/FUNSD-NUMPY-MLP-001")

REGISTRY = Path("research/experiments/experiment_log.csv")

EXPERIMENT_ID = "FUNSD-NUMPY-MLP-001"


def main():
    results = json.loads((OUTPUT / "results.json").read_text())

    evaluation = json.loads((OUTPUT / "evaluation.json").read_text())

    reliability = json.loads((OUTPUT / "reliability.json").read_text())

    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        text=True,
    ).strip()

    metrics = {
        "validation_accuracy": evaluation["accuracy"],
        "validation_macro_f1": evaluation["macro_f1"],
        "validation_macro_precision": evaluation["macro_precision"],
        "validation_macro_recall": evaluation["macro_recall"],
        "validation_weighted_f1": evaluation["weighted_f1"],
        "validation_loss": evaluation["loss"],
        "validation_ece": reliability["ece_10_bins"],
        "validation_brier": reliability["multiclass_brier_score"],
        "high_confidence_errors": reliability["high_confidence_errors"],
        "majority_accuracy": results["majority_baseline"]["accuracy"],
        "majority_macro_f1": results["majority_baseline"]["macro_f1"],
    }

    with REGISTRY.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        fields = reader.fieldnames

        existing = [row for row in reader if row["experiment_id"] != EXPERIMENT_ID]

    if fields is None:
        raise ValueError("Experiment registry has no header")

    for metric, value in metrics.items():
        existing.append(
            {
                "experiment_id": EXPERIMENT_ID,
                "date": date.today().isoformat(),
                "git_commit": commit,
                "dataset": "FUNSD",
                "dataset_version": "original-2019",
                "model": "NumPy MLP 20-64-32-4",
                "config_path": ("configs/experiments/numpy_mlp_baseline.yaml"),
                "seed": 42,
                "metric": metric,
                "value": value,
                "device": "Apple Silicon CPU",
                "runtime_seconds": results["runtime_seconds"],
                "status": "completed",
                "notes": (
                    "Exploratory validation; oracle inputs; "
                    "single seed; source snapshot committed "
                    "after initial execution."
                ),
            }
        )

    with REGISTRY.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(existing)

    print(f"Experiment registered: {EXPERIMENT_ID}")
    print(f"Metrics registered: {len(metrics)}")
    print(f"Source commit: {commit}")


if __name__ == "__main__":
    main()
