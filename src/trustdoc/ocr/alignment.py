import re

import numpy as np

from trustdoc.datasets.funsd import FUNSDDocument
from trustdoc.ocr.engine import sort_reading_order
from trustdoc.schemas.document import BoundingBox, OCRDocumentResult, OCRLine


def box_intersection_area(a: BoundingBox, b: BoundingBox) -> int:
    """Compute pixel intersection area between two bounding boxes."""
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    if ix1 >= ix2 or iy1 >= iy2:
        return 0
    return (ix2 - ix1) * (iy2 - iy1)


def box_iou(a: BoundingBox, b: BoundingBox) -> float:
    """Compute Intersection-over-Union between two bounding boxes."""
    inter = box_intersection_area(a, b)
    if inter == 0:
        return 0.0
    union = a.area + b.area - inter
    return float(inter / union) if union > 0 else 0.0


def box_overlap_over_first(a: BoundingBox, b: BoundingBox) -> float:
    """Fraction of box `a`'s area covered by box `b`."""
    if a.area <= 0:
        return 0.0
    return float(box_intersection_area(a, b) / a.area)


def normalize_text(text: str) -> str:
    """Normalize whitespace and casing for OCR comparison."""
    return re.sub(r"\s+", " ", text.strip().lower())


def levenshtein_distance(a: str, b: str) -> int:
    """Compute character-level Levenshtein edit distance."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)

    prev = list(range(len(b) + 1))
    for i, char_a in enumerate(a, start=1):
        curr = [i]
        for j, char_b in enumerate(b, start=1):
            cost = 0 if char_a == char_b else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def normalized_levenshtein_similarity(pred: str, target: str) -> float:
    """Compute ANLS-style normalized character similarity in [0, 1]."""
    norm_pred = normalize_text(pred)
    norm_target = normalize_text(target)
    if not norm_pred and not norm_target:
        return 1.0
    max_len = max(len(norm_pred), len(norm_target))
    if max_len == 0:
        return 1.0
    dist = levenshtein_distance(norm_pred, norm_target)
    return max(0.0, 1.0 - (dist / max_len))


def match_ocr_lines_to_box(
    ocr_lines: list[OCRLine],
    gt_box: BoundingBox,
    iou_threshold: float = 0.25,
    ocr_cover_threshold: float = 0.5,
) -> list[OCRLine]:
    """Select OCR lines overlapping a ground-truth entity box."""
    matched: list[OCRLine] = []
    for line in ocr_lines:
        iou = box_iou(line.box, gt_box)
        ocr_cov = box_overlap_over_first(line.box, gt_box)
        gt_cov = box_overlap_over_first(gt_box, line.box)
        if iou >= iou_threshold or ocr_cov >= ocr_cover_threshold or gt_cov >= ocr_cover_threshold:
            matched.append(line)
    return sort_reading_order(matched)


def evaluate_ocr_against_funsd(
    ocr_doc: OCRDocumentResult,
    funsd_doc: FUNSDDocument,
    iou_threshold: float = 0.25,
    ocr_cover_threshold: float = 0.5,
) -> dict[str, float | int]:
    """Evaluate OCR extraction quality against a ground-truth FUNSD document."""
    non_empty_entities = [e for e in funsd_doc.entities if str(e["text"]).strip()]

    detected_count = 0
    exact_matches = 0
    similarities: list[float] = []
    best_ious: list[float] = []

    for entity in non_empty_entities:
        x1, y1, x2, y2 = entity["box"]
        gt_box = BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2)
        gt_text = str(entity["text"]).strip()

        matched = match_ocr_lines_to_box(
            ocr_doc.lines,
            gt_box,
            iou_threshold=iou_threshold,
            ocr_cover_threshold=ocr_cover_threshold,
        )

        if matched:
            detected_count += 1
            pred_text = " ".join(line.text for line in matched)
            best_iou = max(box_iou(line.box, gt_box) for line in matched)
        else:
            pred_text = ""
            best_iou = 0.0

        sim = normalized_levenshtein_similarity(pred_text, gt_text)
        similarities.append(sim)
        best_ious.append(best_iou)
        if normalize_text(pred_text) == normalize_text(gt_text):
            exact_matches += 1

    gt_full_text = " ".join(str(e["text"]).strip() for e in non_empty_entities)
    ocr_full_text = " ".join(line.text for line in ocr_doc.lines)

    n = len(non_empty_entities)
    return {
        "non_empty_entities": n,
        "matched_entities": detected_count,
        "entity_detection_recall": float(detected_count / n) if n else 1.0,
        "mean_text_similarity": float(np.mean(similarities)) if similarities else 1.0,
        "exact_match_rate": float(exact_matches / n) if n else 1.0,
        "mean_best_iou": float(np.mean(best_ious)) if best_ious else 0.0,
        "document_text_similarity": normalized_levenshtein_similarity(
            ocr_full_text, gt_full_text
        ),
        "ocr_line_count": len(ocr_doc.lines),
        "mean_ocr_confidence": ocr_doc.quality.mean_ocr_confidence,
        "laplacian_variance": ocr_doc.quality.laplacian_variance,
        "runtime_seconds": ocr_doc.runtime_seconds,
    }
