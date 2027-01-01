from collections.abc import Sequence

import numpy as np

from trustdoc.schemas.document import OCRLine


def sort_reading_order(
    lines: Sequence[OCRLine],
    y_tolerance: float = 10.0,
) -> list[OCRLine]:
    """Order OCR lines top-to-bottom (grouping nearby rows) and left-to-right."""
    if not lines:
        return []

    by_y = sorted(lines, key=lambda line: (line.box.y1, line.box.x1))
    rows: list[list[OCRLine]] = []

    for line in by_y:
        if not rows:
            rows.append([line])
            continue

        row_anchor_y = float(np.mean([item.box.center[1] for item in rows[-1]]))
        if abs(line.box.center[1] - row_anchor_y) <= y_tolerance:
            rows[-1].append(line)
        else:
            rows.append([line])

    ordered: list[OCRLine] = []
    for row in rows:
        ordered.extend(sorted(row, key=lambda item: (item.box.x1, item.box.y1)))
    return ordered


def summarize_ocr_confidence(
    lines: Sequence[OCRLine],
    low_conf_threshold: float = 0.7,
) -> dict[str, float | int]:
    """Compute aggregate OCR confidence statistics across detected lines."""
    if not lines:
        return {
            "ocr_line_count": 0,
            "mean_ocr_confidence": 0.0,
            "min_ocr_confidence": 0.0,
            "low_conf_ratio": 1.0,
        }

    confs = np.asarray([line.confidence for line in lines], dtype=np.float64)
    return {
        "ocr_line_count": len(lines),
        "mean_ocr_confidence": float(np.mean(confs)),
        "min_ocr_confidence": float(np.min(confs)),
        "low_conf_ratio": float(np.mean(confs < low_conf_threshold)),
    }
