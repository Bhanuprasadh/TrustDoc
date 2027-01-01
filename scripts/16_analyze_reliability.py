import argparse
import json
from pathlib import Path

import pandas as pd

from trustdoc.evaluation import (
    FUNSD_LABELS,
    compute_reliability_summary,
    save_reliability_artifacts,
)

OUTPUT = Path("artifacts/experiments/FUNSD-NUMPY-MLP-001")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    output = args.output

    data = pd.read_csv(output / "validation_predictions.csv")
    probabilities = data[[f"probability_{label}" for label in FUNSD_LABELS]].to_numpy()
    targets = pd.Categorical(data["actual_class"], categories=list(FUNSD_LABELS)).codes
    if (targets < 0).any():
        raise ValueError("Unknown actual_class label in predictions CSV")

    metrics, calibration_bins, risk_coverage = compute_reliability_summary(
        targets,
        probabilities,
        n_bins=10,
        high_conf_threshold=0.9,
    )
    save_reliability_artifacts(
        output,
        metrics,
        calibration_bins,
        risk_coverage,
        generate_plots=True,
    )

    print("===== RELIABILITY METRICS =====")
    print(json.dumps(metrics.model_dump(), indent=2))

    print("\n===== SELECTIVE PREDICTION =====")
    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == targets
    for threshold in (0.0, 0.5, 0.7, 0.8, 0.9, 0.95):
        accepted = confidence >= threshold
        count = int(accepted.sum())
        risk = f"{1 - correct[accepted].mean():.4%}" if count else "undefined"
        print(
            f"Threshold: {threshold:.2f} | "
            f"Coverage: {count / len(data):.4%} | "
            f"Risk: {risk} | "
            f"Accepted: {count}"
        )

    print("\nReliability analysis completed.")


if __name__ == "__main__":
    main()
