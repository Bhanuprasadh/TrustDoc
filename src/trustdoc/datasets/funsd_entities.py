from dataclasses import dataclass
from typing import Any

import numpy as np

from trustdoc.datasets.funsd import LABELS, FUNSDDocument
from trustdoc.ocr.alignment import match_ocr_lines_to_box
from trustdoc.schemas.document import BoundingBox, OCRDocumentResult

LABEL_TO_ID: dict[str, int] = {label: index for index, label in enumerate(LABELS)}


def normalize_box_1000(
    box: list[int] | tuple[int, int, int, int],
    width: int,
    height: int,
) -> list[int]:
    """Scale pixel bounding box (x1, y1, x2, y2) into [0, 1000] integer layout coordinates."""
    if width <= 0 or height <= 0:
        raise ValueError("Invalid image dimensions")

    x1, y1, x2, y2 = box
    nx1 = max(0, min(1000, round(1000 * x1 / width)))
    ny1 = max(0, min(1000, round(1000 * y1 / height)))
    nx2 = max(nx1, min(1000, round(1000 * x2 / width)))
    ny2 = max(ny1, min(1000, round(1000 * y2 / height)))
    return [nx1, ny1, nx2, ny2]


@dataclass(frozen=True)
class EntityWordSequence:
    """Word-level representation of a FUNSD document aligned to entity indices."""

    document_id: str
    words: list[str]
    boxes: list[list[int]]
    word_labels: list[int]
    word_entity_indices: list[int]
    entity_ids: list[int]
    entity_labels: list[int]


def extract_oracle_word_sequence(document: FUNSDDocument) -> EntityWordSequence:
    """Extract reading-order oracle words, normalized boxes, and entity alignments."""
    ordered_entities = sorted(
        enumerate(document.entities),
        key=lambda item: (item[1]["box"][1], item[1]["box"][0], item[0]),
    )

    words: list[str] = []
    boxes: list[list[int]] = []
    word_labels: list[int] = []
    word_entity_indices: list[int] = []
    entity_ids: list[int] = []
    entity_labels: list[int] = []

    for ent_idx, (_, entity) in enumerate(ordered_entities):
        label_id = LABEL_TO_ID[str(entity["label"])]
        entity_ids.append(int(entity["id"]))
        entity_labels.append(label_id)

        raw_words = [w for w in entity.get("words", []) if str(w.get("text", "")).strip()]
        if raw_words:
            for word in raw_words:
                words.append(str(word["text"]).strip())
                boxes.append(normalize_box_1000(word["box"], document.width, document.height))
                word_labels.append(label_id)
                word_entity_indices.append(ent_idx)
        else:
            fallback_text = str(entity.get("text", "")).strip() or "[EMPTY]"
            words.append(fallback_text)
            boxes.append(normalize_box_1000(entity["box"], document.width, document.height))
            word_labels.append(label_id)
            word_entity_indices.append(ent_idx)

    return EntityWordSequence(
        document_id=document.document_id,
        words=words,
        boxes=boxes,
        word_labels=word_labels,
        word_entity_indices=word_entity_indices,
        entity_ids=entity_ids,
        entity_labels=entity_labels,
    )


def extract_ocr_word_sequence(
    document: FUNSDDocument,
    ocr_doc: OCRDocumentResult,
    iou_threshold: float = 0.25,
    ocr_cover_threshold: float = 0.5,
) -> EntityWordSequence:
    """Extract OCR-derived words/boxes aligned to FUNSD entity slots for OCR-vs-oracle eval."""
    ordered_entities = sorted(
        enumerate(document.entities),
        key=lambda item: (item[1]["box"][1], item[1]["box"][0], item[0]),
    )

    words: list[str] = []
    boxes: list[list[int]] = []
    word_labels: list[int] = []
    word_entity_indices: list[int] = []
    entity_ids: list[int] = []
    entity_labels: list[int] = []

    for ent_idx, (_, entity) in enumerate(ordered_entities):
        label_id = LABEL_TO_ID[str(entity["label"])]
        entity_ids.append(int(entity["id"]))
        entity_labels.append(label_id)

        x1, y1, x2, y2 = entity["box"]
        gt_box = BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2)
        matched_lines = match_ocr_lines_to_box(
            ocr_doc.lines,
            gt_box,
            iou_threshold=iou_threshold,
            ocr_cover_threshold=ocr_cover_threshold,
        )

        added = False
        for line in matched_lines:
            norm_box = normalize_box_1000(line.box.to_list(), document.width, document.height)
            for token in line.text.split():
                if token.strip():
                    words.append(token.strip())
                    boxes.append(norm_box)
                    word_labels.append(label_id)
                    word_entity_indices.append(ent_idx)
                    added = True

        if not added:
            words.append("[UNK]")
            boxes.append(normalize_box_1000(entity["box"], document.width, document.height))
            word_labels.append(label_id)
            word_entity_indices.append(ent_idx)

    return EntityWordSequence(
        document_id=document.document_id,
        words=words,
        boxes=boxes,
        word_labels=word_labels,
        word_entity_indices=word_entity_indices,
        entity_ids=entity_ids,
        entity_labels=entity_labels,
    )


def pool_word_logits_to_entities(
    word_logits: np.ndarray,
    word_entity_indices: list[int],
    num_entities: int,
) -> np.ndarray:
    """Average word-level logits into entity-level logits and apply stable softmax."""
    num_classes = word_logits.shape[1]
    entity_logits = np.zeros((num_entities, num_classes), dtype=np.float64)
    counts = np.zeros(num_entities, dtype=np.int64)

    for word_idx, ent_idx in enumerate(word_entity_indices):
        entity_logits[ent_idx] += word_logits[word_idx]
        counts[ent_idx] += 1

    valid = counts > 0
    entity_logits[valid] /= counts[valid, None]

    shifted = entity_logits - np.max(entity_logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def chunk_word_indices(
    tokenizer: Any,
    words: list[str],
    max_subwords: int = 480,
    context_overlap_words: int = 32,
) -> list[tuple[int, int, int]]:
    """Split a word list into chunks fitting within Transformer max sequence length.

    Returns tuples of (start_word_idx, end_word_idx, primary_start_word_idx) so
    context words before `primary_start_word_idx` provide left context without
    double-counting predictions or training loss.
    """
    if not words:
        return []

    word_lengths = [max(1, len(tokenizer.tokenize(word))) for word in words]
    chunks: list[tuple[int, int, int]] = []
    primary_start = 0

    while primary_start < len(words):
        start = max(0, primary_start - context_overlap_words) if primary_start > 0 else 0
        total_subwords = 0
        end = start

        while end < len(words) and (total_subwords + word_lengths[end] <= max_subwords or end <= primary_start):
            total_subwords += word_lengths[end]
            end += 1
            if total_subwords >= max_subwords and end > primary_start:
                break

        chunks.append((start, end, primary_start))
        primary_start = end

    return chunks
