from collections import Counter
from pathlib import Path

from trustdoc.datasets.funsd import FUNSDDataset

ROOT = Path("data/raw/funsd/dataset")


def main():
    dataset = FUNSDDataset(ROOT, split="train")

    total_labels = Counter()
    empty_labels = Counter()
    empty_with_words = 0
    empty_with_links = 0

    for document in dataset:
        for entity in document.entities:
            label = entity["label"]
            total_labels[label] += 1

            if not entity["text"].strip():
                empty_labels[label] += 1

                if entity["words"]:
                    empty_with_words += 1

                if entity["linking"]:
                    empty_with_links += 1

    print("===== EMPTY ENTITY ANALYSIS =====")

    for label, total in sorted(total_labels.items()):
        empty = empty_labels[label]

        print(f"{label}: {empty}/{total} ({100 * empty / total:.2f}%)")

    print(f"\nTotal empty entities: {sum(empty_labels.values())}")
    print(f"Empty entities with words: {empty_with_words}")
    print(f"Empty entities with links: {empty_with_links}")


if __name__ == "__main__":
    main()
