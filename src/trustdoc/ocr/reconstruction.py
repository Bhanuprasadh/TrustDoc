import re
from typing import Any

from trustdoc.schemas.document import BoundingBox, OCRDocumentResult, OCRLine

_SPACED_SEP_RE = re.compile(r"\s*([/-])\s*(?=\d)")
_MULTI_SPACE_RE = re.compile(r"\s+")
_SUMMARY_PATTERNS = (
    "summarize",
    "summary",
    "overview",
    "what is this document",
    "what is in this document",
    "explain this document",
    "what does this document say",
    "key fields",
    "all fields",
)


def heal_ocr_text(text: str) -> str:
    """Repair common scanned-OCR spacing/hyphenation artifacts while preserving content."""
    cleaned = _MULTI_SPACE_RE.sub(" ", text.strip())
    # Rejoin spaced numeric dates and telephone/code delimiters (e.g. "12/ 10/ 96" -> "12/10/96")
    cleaned = re.sub(r"(?<=\d)\s*([/-])\s*(?=\d)", r"\1", cleaned)
    cleaned = re.sub(r"\s+([:.,;?])", r"\1", cleaned)
    # Fix common trailing OCR artifact on "FAX NOv" / "PHONE NOv"
    cleaned = re.sub(r"\bNOv\b", "NO.", cleaned)
    return cleaned


def reconstruct_ocr_document(
    ocr_doc: OCRDocumentResult,
    max_horizontal_gap_px: int = 16,
    max_vertical_offset_px: int = 10,
) -> OCRDocumentResult:
    """Heal incomplete/split horizontal OCR tokens and normalize punctuation artifacts."""
    if not ocr_doc.lines:
        return ocr_doc

    ordered = sorted(ocr_doc.lines, key=lambda line: (line.box.y1, line.box.x1))
    merged: list[OCRLine] = []

    for line in ordered:
        healed_text = heal_ocr_text(line.text)
        if not healed_text:
            continue

        if merged:
            prev = merged[-1]
            same_row = abs(prev.box.center[1] - line.box.center[1]) <= max_vertical_offset_px
            gap = line.box.x1 - prev.box.x2
            similar_height = abs(prev.box.height - line.box.height) <= max(
                10, int(0.4 * max(prev.box.height, line.box.height))
            )
            # Join fragmented sub-words only across narrow horizontal gaps without terminal colons
            if (
                same_row
                and similar_height
                and -6 <= gap <= max_horizontal_gap_px
                and not prev.text.endswith(":")
            ):
                joiner = "" if (prev.text.endswith("-") or prev.text.endswith("/")) else " "
                combined_text = heal_ocr_text(f"{prev.text}{joiner}{healed_text}")
                combined_box = BoundingBox(
                    x1=min(prev.box.x1, line.box.x1),
                    y1=min(prev.box.y1, line.box.y1),
                    x2=max(prev.box.x2, line.box.x2),
                    y2=max(prev.box.y2, line.box.y2),
                )
                combined_conf = float((prev.confidence + line.confidence) / 2.0)
                merged[-1] = OCRLine(text=combined_text, box=combined_box, confidence=combined_conf)
                continue

        merged.append(OCRLine(text=healed_text, box=line.box, confidence=line.confidence))

    return ocr_doc.model_copy(update={"lines": merged})


def extract_key_value_pairs(
    ocr_doc: OCRDocumentResult,
    max_horizontal_distance_px: int = 320,
    max_vertical_distance_px: int = 55,
) -> list[dict[str, Any]]:
    """Pair likely form labels with their nearest right-adjacent or below value line."""
    lines = ocr_doc.lines
    pairs: list[dict[str, Any]] = []
    used_value_indices: set[int] = set()

    for i, key_line in enumerate(lines):
        key_text = key_line.text.strip()
        looks_like_key = key_text.endswith((":", "?")) or (
            len(key_text.split()) <= 3 and key_text.isupper() and len(key_text) >= 2
        )
        if not looks_like_key or len(key_text) < 2:
            continue

        kx, ky = key_line.box.center
        best_idx: int | None = None
        best_dist = float("inf")

        for j, val_line in enumerate(lines):
            if j == i or j in used_value_indices:
                continue
            val_text = val_line.text.strip()
            if not val_text or val_text.endswith(":"):
                continue
            vx, vy = val_line.box.center
            same_row_right = abs(vy - ky) <= 22 and 0 <= (val_line.box.x1 - key_line.box.x2) <= max_horizontal_distance_px
            just_below = abs(vx - kx) <= 120 and 0 <= (val_line.box.y1 - key_line.box.y2) <= max_vertical_distance_px
            if same_row_right or just_below:
                dist = abs(vx - kx) + 1.5 * abs(vy - ky)
                if dist < best_dist:
                    best_dist = dist
                    best_idx = j

        if best_idx is not None:
            used_value_indices.add(best_idx)
            pairs.append(
                {
                    "key": key_text.rstrip(":? "),
                    "value": lines[best_idx].text,
                    "anchor_box": key_line.box,
                    "answer_box": lines[best_idx].box,
                }
            )

    return pairs


def is_summary_intent(question: str) -> bool:
    """Detect whether the user is asking for a general document summary or key-field overview."""
    lowered = question.strip().lower()
    return any(pattern in lowered for pattern in _SUMMARY_PATTERNS)


def build_conversational_reply(
    question: str,
    predicted_answer: str,
    decision: str,
    reliability_score: float,
    raw_confidence: float,
    evidence_premise: str,
    reasons: list[str],
    ocr_line_count: int,
) -> str:
    """Format a clear, natural-language grounded explanation suitable for chat display."""
    rel_pct = f"{reliability_score * 100:.1f}%"
    raw_pct = f"{raw_confidence * 100:.1f}%"

    if decision == "ABSTAIN":
        if not predicted_answer.strip():
            return (
                f"I searched all {ocr_line_count} recognized text regions on this page and could not "
                f"find sufficient evidence to answer \"{question}\". Rather than guessing, I have "
                f"abstained from answering (calibrated reliability: {rel_pct})."
            )
        reason_hint = (
            " Specifically, the question terms or supporting text could not be verified reliably on this page."
            if reasons
            else ""
        )
        return (
            f"I abstained from answering \"{question}\" because the candidate text could not be "
            f"verified against surrounding document evidence (calibrated reliability: {rel_pct}, "
            f"even though raw model confidence was {raw_pct}).{reason_hint}"
        )

    if decision == "REVIEW":
        return (
            f"The likely answer is **{predicted_answer}**; however, this extraction has moderate "
            f"uncertainty (calibrated reliability: {rel_pct}; raw model confidence: {raw_pct}). "
            f"Please confirm it against the highlighted source region before relying on it."
        )

    snippet_clause = (
        f' Supported by nearby document context: "{evidence_premise}".'
        if evidence_premise
        else ""
    )
    return (
        f"Based on the document, the answer is **{predicted_answer}** "
        f"(calibrated reliability: {rel_pct}; raw model confidence: {raw_pct}).{snippet_clause}"
    )
