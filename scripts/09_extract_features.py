import json
from pathlib import Path

import numpy as np

from trustdoc.datasets.funsd import LABELS, FUNSDDataset
from trustdoc.features.entity_features import (
    FEATURE_NAMES,
    extract_entity_features,
)

ROOT = Path("data/raw/funsd/dataset")
SPLITS = Path("configs/datasets/funsd_splits.json")
OUTPUT = Path("data/processed/funsd")

LABEL_TO_ID = {label: index for index, label in enumerate(LABELS)}


def main():
    splits = json.loads(SPLITS.read_text(encoding="utf-8"))

    dataset = FUNSDDataset(ROOT, split="train")

    documents = {doc.document_id: doc for doc in dataset}

    OUTPUT.mkdir(parents=True, exist_ok=True)

    for split in ("train", "validation"):
        features = []
        labels = []
        document_ids = []
        entity_ids = []

        for document_id in splits[split]:
            document = documents[document_id]

            for entity in document.entities:
                vector = extract_entity_features(
                    entity,
                    document.width,
                    document.height,
                )

                features.append(vector)
                labels.append(LABEL_TO_ID[entity["label"]])
                document_ids.append(document_id)
                entity_ids.append(entity["id"])

        x = np.asarray(features, dtype=np.float32)
        y = np.asarray(labels, dtype=np.int64)

        assert x.shape == (len(y), len(FEATURE_NAMES))
        assert np.isfinite(x).all()

        np.savez_compressed(
            OUTPUT / f"{split}.npz",
            X=x,
            y=y,
            document_ids=np.asarray(document_ids),
            entity_ids=np.asarray(entity_ids),
            feature_names=np.asarray(FEATURE_NAMES),
        )

        print(f"\n===== {split.upper()} =====")
        print(f"Features: {x.shape}")
        print(f"Labels: {y.shape}")
        print(f"Finite values: {np.isfinite(x).all()}")

        print(f"Saved: {OUTPUT / f'{split}.npz'}")

    metadata = {
        "feature_names": list(FEATURE_NAMES),
        "label_mapping": LABEL_TO_ID,
        "feature_count": len(FEATURE_NAMES),
        "seed": splits["seed"],
    }

    (OUTPUT / "metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
