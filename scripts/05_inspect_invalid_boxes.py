from collections import Counter
from pathlib import Path

from trustdoc.datasets.funsd import FUNSDDataset
from trustdoc.datasets.validation import is_valid_box

ROOT = Path("data/raw/funsd/dataset")


def box_issue(box, width, height):
    if not isinstance(box, list) or len(box) != 4:
        return "malformed_box"

    if not all(isinstance(value, int) for value in box):
        return "invalid_coordinate_type"

    x1, y1, x2, y2 = box

    if x1 > x2 or y1 > y2:
        return "reversed_coordinates"

    if x1 == x2 or y1 == y2:
        return "zero_area"

    if x1 < 0 or y1 < 0:
        return "negative_coordinates"

    if x2 > width or y2 > height:
        return "out_of_bounds"

    return "unknown"


def main():
    dataset = FUNSDDataset(ROOT, split="train")
    counts = Counter()

    for document in dataset:
        for entity in document.entities:
            boxes = [("entity", entity["box"])]

            boxes.extend(("word", word["box"]) for word in entity["words"])

            for level, box in boxes:
                if is_valid_box(box, document.width, document.height):
                    continue

                reason = box_issue(box, document.width, document.height)

                key = f"{level}_{reason}"
                counts[key] += 1

                if counts[key] <= 3:
                    print(
                        {
                            "document": document.document_id,
                            "entity_id": entity["id"],
                            "level": level,
                            "box": box,
                            "image_size": [
                                document.width,
                                document.height,
                            ],
                            "reason": reason,
                        }
                    )

    print("\n===== BOUNDING BOX ISSUE SUMMARY =====")

    for category, count in counts.most_common():
        print(f"{category}: {count}")

    print(f"Total invalid boxes: {sum(counts.values())}")


if __name__ == "__main__":
    main()
