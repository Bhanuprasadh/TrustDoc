import re
from typing import Any

from trustdoc.schemas.document import BoundingBox, OCRDocumentResult, OCRLine

_SPACED_SEP_RE = re.compile(r"\s*([/-])\s*(?=\d)")
_MULTI_SPACE_RE = re.compile(r"\s+")
_INLINE_KV_RE = re.compile(r"^([A-Za-z][A-Za-z0-9 ./&-]{1,30}?)\s*:\s+(.+)$")
_PACKED_KV_RE = re.compile(r"^([A-Z][A-Z0-9 ./&-]{1,24}):([A-Za-z0-9].+)$")
_PRINT_HEADER_URL_RE = re.compile(r"^(?:\d{1,2}/\d{1,2}/\d{2,4},?\s+\d{1,2}:\d{2}|[\d.]+/\S+)")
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
            # Only merge fragmented visual OCR chunks or explicit trailing hyphen/slash breaks;
            # keep distinct native-PDF table columns (both conf == 1.0) separate.
            fragmented_chunk = prev.confidence < 0.999 or line.confidence < 0.999
            trailing_joiner = prev.text.endswith(("-", "/"))
            if (
                same_row
                and similar_height
                and -6 <= gap <= max_horizontal_gap_px
                and not prev.text.endswith(":")
                and (fragmented_chunk or trailing_joiner)
            ):
                joiner = "" if trailing_joiner else " "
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


def _split_inline_key_value(text: str) -> tuple[str, str] | None:
    """Extract an inline 'Key: Value' pair from one line when unambiguous."""
    stripped = text.strip()
    if not stripped or "http://" in stripped or "https://" in stripped or _PRINT_HEADER_URL_RE.match(stripped):
        return None
    for regex in (_INLINE_KV_RE, _PACKED_KV_RE):
        match = regex.match(stripped)
        if match:
            key = match.group(1).strip(" :?")
            val = match.group(2).strip()
            if len(key) >= 2 and any(c.isalpha() for c in key) and not key.isdigit() and val:
                return key, val
    return None


def _looks_like_form_key(text: str) -> bool:
    """Identify genuine form labels without mistaking document titles or ID codes for keys."""
    t = text.strip()
    if len(t) < 2 or len(t) > 34 or _PRINT_HEADER_URL_RE.match(t):
        return False
    alpha_count = sum(1 for c in t if c.isalpha())
    if alpha_count < 2 or _split_inline_key_value(t) is not None:
        return False
    if t.endswith((":", "?")):
        return True
    if any(c.isdigit() for c in t):
        return False
    words = t.split()
    if len(words) == 1 and t.isupper() and 2 <= len(t) <= 12:
        return True
    return bool(1 <= len(words) <= 2 and all(w[0].isupper() for w in words if w[0].isalpha()))


def is_noise_header_line(text: str) -> bool:
    """Detect browser print timestamps/URLs so summaries prioritize document content."""
    return bool(_PRINT_HEADER_URL_RE.match(text.strip()))


def extract_key_value_pairs(
    ocr_doc: OCRDocumentResult,
    max_horizontal_distance_px: int = 260,
    max_vertical_distance_px: int = 45,
) -> list[dict[str, Any]]:
    """Pair likely form labels with their nearest unobstructed right-adjacent or below value."""
    lines = ocr_doc.lines
    pairs: list[dict[str, Any]] = []
    used_indices: set[int] = set()
    seen_keys: set[str] = set()

    # Pass 1: inline "Key: Value" lines
    for idx, line in enumerate(lines):
        inline = _split_inline_key_value(line.text)
        if inline is None:
            continue
        key, value = inline
        key_norm = key.lower()
        if key_norm not in seen_keys:
            seen_keys.add(key_norm)
            used_indices.add(idx)
            pairs.append(
                {
                    "key": key,
                    "value": value,
                    "anchor_box": line.box,
                    "answer_box": line.box,
                }
            )

    # Pass 2: spatial key -> value pairing (colon/question labels first, then short labels)
    ordered_key_indices = sorted(
        range(len(lines)),
        key=lambda idx: (0 if lines[idx].text.strip().endswith((":", "?")) else 1, idx),
    )
    for i in ordered_key_indices:
        if i in used_indices:
            continue
        key_line = lines[i]
        key_text = key_line.text.strip()
        if not _looks_like_form_key(key_text):
            continue

        has_explicit_punct = key_text.endswith((":", "?"))
        max_dx = max_horizontal_distance_px if has_explicit_punct else 125
        kx, ky = key_line.box.center
        best_idx: int | None = None
        best_score = float("inf")

        for j, val_line in enumerate(lines):
            if j == i or j in used_indices:
                continue
            val_text = val_line.text.strip()
            if (
                not val_text
                or not any(c.isalnum() for c in val_text)
                or val_text.endswith((":", "?"))
                or _split_inline_key_value(val_text) is not None
                or is_noise_header_line(val_text)
            ):
                continue

            vx, vy = val_line.box.center
            dx = val_line.box.x1 - key_line.box.x2
            dy = val_line.box.y1 - key_line.box.y2
            same_row_right = abs(vy - ky) <= 16 and -4 <= dx <= max_dx
            # If this line is another column's Title-Case label far away from an unpunctuated key,
            # avoid falsely pairing an empty field with the next column's label.
            val_words = val_text.split()
            looks_like_adjacent_label = (
                len(val_words) <= 2
                and not any(c.isdigit() for c in val_text)
                and not val_text.isupper()
                and all(w[0].isupper() for w in val_words if w[0].isalpha())
            )
            if same_row_right and not has_explicit_punct and dx > 95 and looks_like_adjacent_label:
                continue
            just_below = (
                has_explicit_punct
                and abs(val_line.box.x1 - key_line.box.x1) <= 45
                and 0 <= dy <= max_vertical_distance_px
            )
            if not (same_row_right or just_below):
                continue

            # Ensure no intervening cell lies between key and candidate value on the same row
            if same_row_right:
                blocked = any(
                    k not in (i, j)
                    and abs(lines[k].box.center[1] - ky) <= 16
                    and lines[k].box.x1 >= key_line.box.x2 - 2
                    and lines[k].box.x2 <= val_line.box.x1 + 2
                    for k in range(len(lines))
                )
                if blocked:
                    continue
                score = dx + 1.5 * abs(vy - ky)
            else:
                score = 80.0 + dy + abs(vx - kx)

            if score < best_score:
                best_score = score
                best_idx = j

        if best_idx is not None:
            clean_key = key_text.rstrip(":? ")
            key_norm = clean_key.lower()
            if key_norm not in seen_keys:
                seen_keys.add(key_norm)
                used_indices.add(i)
                used_indices.add(best_idx)
                pairs.append(
                    {
                        "key": clean_key,
                        "value": lines[best_idx].text,
                        "anchor_box": key_line.box,
                        "answer_box": lines[best_idx].box,
                    }
                )

    # Restore visual top-to-bottom order of detected fields
    pairs.sort(key=lambda item: (item["anchor_box"].y1, item["anchor_box"].x1))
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
        f'\n\nSupporting evidence: "{evidence_premise}"'
        if evidence_premise
        else ""
    )
    return (
        f"Based on the document, the answer is **{predicted_answer}** "
        f"(calibrated reliability: {rel_pct}; raw model confidence: {raw_pct}).{snippet_clause}"
    )



_LIST_QUERY_HINTS = (
    "list",
    "all ",
    "what are the",
    "skills",
    "experience",
    "education",
    "projects",
    "items",
    "contact",
    "details",
    "sections",
)
_Q_STOPWORDS = frozenset(
    {
        "what",
        "which",
        "when",
        "where",
        "this",
        "that",
        "these",
        "those",
        "from",
        "with",
        "does",
        "have",
        "list",
        "show",
        "give",
        "document",
        "page",
        "about",
    }
)


def is_list_or_section_intent(question: str) -> bool:
    """Detect whether a question asks for multi-line list or section content."""
    lowered = question.strip().lower()
    return any(hint in lowered for hint in _LIST_QUERY_HINTS)


def extract_section_evidence_answer(
    ocr_doc: OCRDocumentResult,
    question: str,
    max_items: int = 6,
) -> dict[str, Any] | None:
    """Collect grounded multi-line evidence matching a list or section query on one page."""
    q_tokens = [
        tok
        for tok in re.findall(r"[a-z0-9]+", question.lower())
        if len(tok) >= 3 and tok not in _Q_STOPWORDS
    ]
    if not q_tokens or not ocr_doc.lines:
        return None

    lines = ocr_doc.lines
    best_idx = -1
    best_score = 0.0
    for idx, line in enumerate(lines):
        ltoks = set(re.findall(r"[a-z0-9]+", line.text.lower()))
        if not ltoks:
            continue
        overlap = sum(1 for t in q_tokens if t in ltoks) / len(q_tokens)
        if overlap > best_score:
            best_score = overlap
            best_idx = idx

    if best_idx < 0 or best_score < 0.34:
        return None

    anchor_line = lines[best_idx]
    anchor_text = anchor_line.text.strip()
    inline = _split_inline_key_value(anchor_text)

    # Gather matching section body lines below the header (up to next major header or gap)
    collected: list[OCRLine] = []
    if inline is not None:
        collected.append(anchor_line)
    for j in range(best_idx + 1, min(len(lines), best_idx + 1 + max_items)):
        cand = lines[j]
        vert_gap = cand.box.y1 - (collected[-1].box.y2 if collected else anchor_line.box.y2)
        if vert_gap > 140:
            break
        if _looks_like_form_key(cand.text) and len(collected) >= 1 and vert_gap > 45:
            break
        if is_noise_header_line(cand.text):
            continue
        collected.append(cand)

    if not collected:
        return None

    items = [line.text.strip() for line in collected if line.text.strip()]
    if not items:
        return None

    compact_answer = inline[1] if (inline and len(items) == 1) else "; ".join(items[:4])
    answer_box = BoundingBox(
        x1=min(l.box.x1 for l in collected),
        y1=min(l.box.y1 for l in collected),
        x2=max(l.box.x2 for l in collected),
        y2=max(l.box.y2 for l in collected),
    )
    return {
        "answer": compact_answer,
        "items": items,
        "anchor_box": anchor_line.box,
        "answer_box": answer_box,
        "anchor_text": anchor_text,
        "overlap": best_score,
    }
