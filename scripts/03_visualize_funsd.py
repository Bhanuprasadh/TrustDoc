from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
from PIL import Image

from trustdoc.datasets.funsd import FUNSDDataset

ROOT = Path("data/raw/funsd/dataset")
OUTPUT = Path("artifacts/figures/funsd_sample.png")

COLORS = {
    "header": "#2563eb",
    "question": "#ea580c",
    "answer": "#16a34a",
    "other": "#64748b",
}


def main():
    dataset = FUNSDDataset(ROOT, split="train")
    document = dataset[0]

    with Image.open(document.image_path) as image:
        fig, ax = plt.subplots(figsize=(10, 13))
        ax.imshow(image)

    for entity in document.entities:
        x1, y1, x2, y2 = entity["box"]
        color = COLORS.get(entity["label"], "black")

        rectangle = Rectangle(
            (x1, y1),
            x2 - x1,
            y2 - y1,
            linewidth=1.5,
            edgecolor=color,
            facecolor="none",
        )

        ax.add_patch(rectangle)

        ax.text(
            x1,
            y1 - 3,
            str(entity["id"]),
            fontsize=6,
            color="white",
            bbox={
                "facecolor": color,
                "edgecolor": "none",
                "pad": 1,
            },
        )

    legend = [
        Patch(
            facecolor="none",
            edgecolor=color,
            label=label.title(),
        )
        for label, color in COLORS.items()
    ]

    ax.legend(handles=legend, loc="upper right")
    ax.set_title(f"FUNSD Document: {document.document_id}")
    ax.axis("off")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        OUTPUT,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Visualization saved: {OUTPUT}")


if __name__ == "__main__":
    main()
