import json
from collections import Counter
from pathlib import Path

from trustdoc.datasets.funsd import LABELS, FUNSDDataset

ROOT = Path("data/raw/funsd/dataset")
SPLITS = Path("configs/datasets/funsd_splits.json")


def main():
    splits = json.loads(SPLITS.read_text(encoding="utf-8"))

    dataset = FUNSDDataset(ROOT, split="train")

    documents = {document.document_id: document for document in dataset}

    for split in ("train", "validation"):
        counts = Counter()

        for document_id in splits[split]:
            document = documents[document_id]

            counts.update(entity["label"] for entity in document.entities)

        total = sum(counts.values())

        print(f"\n===== {split.upper()} =====")
        print(f"Documents: {len(splits[split])}")
        print(f"Entities: {total}")

        for label in LABELS:
            count = counts[label]

            print(f"{label}: {count} ({100 * count / total:.2f}%)")

        assert all(counts[label] > 0 for label in LABELS)

    print("\nAll classes represented in both splits.")


if __name__ == "__main__":
    main()
