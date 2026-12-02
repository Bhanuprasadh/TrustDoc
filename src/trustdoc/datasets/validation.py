from trustdoc.datasets.funsd import LABELS, FUNSDDocument


def is_valid_box(box, width, height):
    if not isinstance(box, list) or len(box) != 4:
        return False

    if not all(isinstance(value, int) for value in box):
        return False

    x1, y1, x2, y2 = box

    return 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height


def validate_document(document: FUNSDDocument) -> list[str]:
    issues = []

    entity_ids = [entity["id"] for entity in document.entities]

    valid_ids = set(entity_ids)

    if len(entity_ids) != len(valid_ids):
        issues.append("Duplicate entity IDs")

    for entity in document.entities:
        entity_id = entity["id"]

        if entity["label"] not in LABELS:
            issues.append(f"Entity {entity_id}: Invalid label")

        if not is_valid_box(
            entity["box"],
            document.width,
            document.height,
        ):
            issues.append(f"Entity {entity_id}: Invalid bounding box")

        if not entity["text"].strip():
            issues.append(f"Entity {entity_id}: Empty text")

        for index, word in enumerate(entity["words"]):
            if not is_valid_box(
                word["box"],
                document.width,
                document.height,
            ):
                issues.append(
                    f"Entity {entity_id}, word {index}: Invalid word bounding box"
                )

        for relation in entity["linking"]:
            if len(relation) != 2:
                issues.append(f"Entity {entity_id}: Malformed relation")
                continue

            if any(node not in valid_ids for node in relation):
                issues.append(f"Entity {entity_id}: Broken relation {relation}")

    return issues
