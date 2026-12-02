from collections import Counter
from pathlib import Path

from trustdoc.datasets.funsd import FUNSDDataset

ROOT = Path("data/raw/funsd/dataset")


def main():
    dataset = FUNSDDataset(ROOT, split="train")

    print("===== FUNSD TRAINING DATASET =====")
    print(f"Documents: {len(dataset)}")

    labels = Counter()
    total_entities = 0
    total_words = 0
    total_relations = 0

    for document in dataset:
        relations = set()

        for entity in document.entities:
            labels[entity["label"]] += 1
            total_entities += 1
            total_words += len(entity["words"])

            for relation in entity["linking"]:
                relations.add(tuple(relation))

        total_relations += len(relations)

    print(f"Entities: {total_entities}")
    print(f"Words: {total_words}")
    print(f"Relations: {total_relations}")

    print("\n===== CLASS DISTRIBUTION =====")

    for label, count in sorted(labels.items()):
        percentage = count / total_entities * 100
        print(f"{label}: {count} ({percentage:.2f}%)")

    document = dataset[0]

    print("\n===== SAMPLE DOCUMENT =====")
    print(f"Document ID: {document.document_id}")
    print(f"Image size: {document.width} x {document.height}")
    print(f"Entities: {len(document.entities)}")

    print("\n===== FIRST FIVE ENTITIES =====")

    for entity in document.entities[:5]:
        print(
            {
                "id": entity["id"],
                "text": entity["text"],
                "label": entity["label"],
                "box": entity["box"],
                "linking": entity["linking"],
            }
        )


if __name__ == "__main__":
    main()
