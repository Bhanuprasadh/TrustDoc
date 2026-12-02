
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path("data/processed/funsd")
FIGURES = Path("artifacts/figures/funsd")
METRICS = Path("artifacts/metrics")

LABELS = ["Header", "Question", "Answer", "Other"]


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    METRICS.mkdir(parents=True, exist_ok=True)

    with np.load(ROOT / "train.npz") as data:
        x = data["X"]
        y = data["y"]
        names = data["feature_names"]

    frame = pd.DataFrame(x, columns=names)

    # 1. Descriptive statistics
    statistics = frame.describe().T

    statistics.to_csv(
        METRICS / "funsd_feature_statistics.csv"
    )

    # 2. Class distribution
    counts = np.bincount(y, minlength=4)

    fig, ax = plt.subplots(figsize=(8, 5))

    bars = ax.bar(LABELS, counts)
    ax.bar_label(bars)
    ax.set_title("FUNSD Training Class Distribution")
    ax.set_ylabel("Number of entities")

    fig.tight_layout()
    fig.savefig(
        FIGURES / "class_distribution.png", dpi=300
    )
    plt.close(fig)

    # 3. Feature distributions
    frame.hist(
        bins=30,
        figsize=(16, 12),
        layout=(5, 4),
    )

    fig = plt.gcf()
    fig.tight_layout()
    fig.savefig(
        FIGURES / "feature_distributions.png", dpi=300
    )
    plt.close(fig)

    # 4. Feature correlation matrix
    correlation = frame.corr()

    fig, ax = plt.subplots(figsize=(12, 10))

    image = ax.imshow(
        correlation,
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
    )

    ax.set_xticks(
        range(len(names)), names, rotation=90
    )
    ax.set_yticks(range(len(names)), names)

    fig.colorbar(image, ax=ax)
    ax.set_title("Training Feature Correlation Matrix")

    fig.tight_layout()
    fig.savefig(
        FIGURES / "feature_correlation.png", dpi=300
    )
    plt.close(fig)

    # 5. Entity spatial distribution
    fig, ax = plt.subplots(figsize=(8, 10))

    for label_id, label in enumerate(LABELS):
        mask = y == label_id

        ax.scatter(
            frame.loc[mask, "center_x"],
            frame.loc[mask, "center_y"],
            s=8,
            alpha=0.35,
            label=label,
        )

    ax.set_xlim(0, 1)
    ax.set_ylim(1, 0)
    ax.set_xlabel("Normalized center X")
    ax.set_ylabel("Normalized center Y")
    ax.set_title("Entity Spatial Distribution")
    ax.legend()

    fig.tight_layout()
    fig.savefig(
        FIGURES / "spatial_distribution.png", dpi=300
    )
    plt.close(fig)

    # 6. Machine-readable summary
    summary = {
        "entities": len(y),
        "features": x.shape[1],
        "class_counts": {
            label: int(count)
            for label, count in zip(
                LABELS, counts, strict=True
            )
        },
        "missing_values": int(
            frame.isna().sum().sum()
        ),
        "empty_text_entities": int(
            frame["is_empty_text"].sum()
        ),
        "constant_features": [
            str(name)
            for name in frame.columns
            if frame[name].nunique() == 1
        ],
    }

    (METRICS / "funsd_eda_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("===== FUNSD EDA SUMMARY =====")
    print(json.dumps(summary, indent=2))
    print(f"\nFigures saved: {FIGURES}")
    print(f"Metrics saved: {METRICS}")


if __name__ == "__main__":
    main()
