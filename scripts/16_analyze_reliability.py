import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUTPUT = Path("artifacts/experiments/FUNSD-NUMPY-MLP-001")

LABELS = ["header", "question", "answer", "other"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    output = args.output

    data = pd.read_csv(output / "validation_predictions.csv")

    probabilities = data[[f"probability_{label}" for label in LABELS]].to_numpy()

    confidence = probabilities.max(axis=1)

    targets = pd.Categorical(
        data["actual_class"],
        categories=LABELS,
    ).codes

    predictions = probabilities.argmax(axis=1)
    correct = predictions == targets

    assert np.all(targets >= 0)

    np.testing.assert_allclose(
        probabilities.sum(axis=1),
        1.0,
        atol=1e-6,
    )

    # Multiclass Brier score.
    one_hot = np.eye(len(LABELS))[targets]

    brier = np.mean(
        np.sum(
            (probabilities - one_hot) ** 2,
            axis=1,
        )
    )

    # Top-label expected calibration error.
    bin_edges = np.linspace(0, 1, 11)
    calibration_records = []
    ece = 0.0

    for index in range(10):
        lower = bin_edges[index]
        upper = bin_edges[index + 1]

        if index == 9:
            mask = (confidence >= lower) & (confidence <= upper)
        else:
            mask = (confidence >= lower) & (confidence < upper)

        count = int(mask.sum())

        if count == 0:
            continue

        accuracy = float(correct[mask].mean())
        mean_confidence = float(confidence[mask].mean())

        ece += count / len(data) * abs(accuracy - mean_confidence)

        calibration_records.append(
            {
                "lower": lower,
                "upper": upper,
                "count": count,
                "accuracy": accuracy,
                "mean_confidence": mean_confidence,
            }
        )

    calibration = pd.DataFrame(calibration_records)

    calibration.to_csv(
        output / "calibration_bins.csv",
        index=False,
    )

    # Confidence-based selective prediction.
    records = []

    for threshold in np.linspace(0, 1, 101):
        accepted = confidence >= threshold
        count = int(accepted.sum())

        coverage = count / len(data)

        risk = float(1 - correct[accepted].mean()) if count else np.nan

        records.append(
            {
                "threshold": threshold,
                "accepted": count,
                "coverage": coverage,
                "selective_risk": risk,
            }
        )

    selective = pd.DataFrame(records)

    selective.to_csv(
        output / "risk_coverage.csv",
        index=False,
    )

    high_confidence = confidence >= 0.9

    metrics = {
        "samples": len(data),
        "ece_10_bins": float(ece),
        "multiclass_brier_score": float(brier),
        "mean_confidence": float(confidence.mean()),
        "accuracy": float(correct.mean()),
        "high_confidence_predictions": int(high_confidence.sum()),
        "high_confidence_errors": int((high_confidence & ~correct).sum()),
    }

    (output / "reliability.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )

    print("===== RELIABILITY METRICS =====")
    print(json.dumps(metrics, indent=2))

    print("\n===== SELECTIVE PREDICTION =====")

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

    # Reliability diagram.
    fig, ax = plt.subplots(figsize=(7, 6))

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Perfect calibration",
    )

    ax.scatter(
        calibration["mean_confidence"],
        calibration["accuracy"],
        s=50,
        label="Observed calibration",
    )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Mean predicted confidence")
    ax.set_ylabel("Observed accuracy")
    ax.set_title(f"Reliability Diagram — ECE: {ece:.4f}")
    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        output / "figures/reliability_diagram.png",
        dpi=300,
    )

    plt.close(fig)

    # Risk-coverage curve.
    valid = selective.dropna(subset=["selective_risk"]).sort_values("coverage")

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.plot(
        valid["coverage"],
        valid["selective_risk"],
    )

    ax.set_xlabel("Coverage")
    ax.set_ylabel("Selective risk")
    ax.set_title("Confidence-Based Risk-Coverage Curve")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        output / "figures/risk_coverage.png",
        dpi=300,
    )

    plt.close(fig)

    print("\nReliability analysis completed.")


if __name__ == "__main__":
    main()
