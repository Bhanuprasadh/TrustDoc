from collections.abc import Sequence

import numpy as np

from trustdoc.ocr.alignment import normalized_levenshtein_similarity
from trustdoc.qa.funsd_qa import clean_question_label
from trustdoc.qa.metrics import normalize_qa_answer
from trustdoc.retrieval.retrievers import tokenize_for_retrieval
from trustdoc.schemas.qa import DocumentRegion


def compute_question_grounding_signals(
    question_raw: str,
    regions: Sequence[DocumentRegion],
) -> tuple[float, float, DocumentRegion | None]:
    """Measure how well a question label matches regions on the document page."""
    clean_q = clean_question_label(question_raw)
    q_tokens = set(tokenize_for_retrieval(clean_q))
    if not regions or not q_tokens:
        return 0.0, 0.0, None

    best_tok_cov = 0.0
    best_char_sim = 0.0
    best_region: DocumentRegion | None = None
    best_combined = -1.0

    for region in regions:
        r_tokens = set(tokenize_for_retrieval(region.text))
        tok_cov = len(q_tokens & r_tokens) / len(q_tokens)
        char_sim = normalized_levenshtein_similarity(clean_q, clean_question_label(region.text))
        best_tok_cov = max(best_tok_cov, tok_cov)
        best_char_sim = max(best_char_sim, char_sim)

        combined = 0.6 * tok_cov + 0.4 * char_sim
        if combined > best_combined:
            best_combined = combined
            best_region = region

    return float(best_tok_cov), float(best_char_sim), best_region


def compute_answer_grounding_signals(
    predicted_answer: str,
    anchor_region: DocumentRegion | None,
    regions: Sequence[DocumentRegion],
    proximity_scale_px: float = 300.0,
    alignment_tolerance_px: float = 30.0,
) -> tuple[float, float, float, DocumentRegion | None]:
    """Measure answer-to-region grounding and spatial proximity to the question anchor."""
    ans_norm = normalize_qa_answer(predicted_answer)
    if not ans_norm or not regions:
        return 0.0, 0.0, 0.0, None

    best_match = 0.0
    best_ans_region: DocumentRegion | None = None

    for region in regions:
        reg_norm = normalize_qa_answer(region.text)
        if not reg_norm:
            continue
        if ans_norm == reg_norm:
            score = 1.0
        elif ans_norm in reg_norm:
            score = 0.9
        else:
            score = normalized_levenshtein_similarity(ans_norm, reg_norm)

        if score > best_match:
            best_match = score
            best_ans_region = region

    if anchor_region is None or best_ans_region is None or best_match < 0.35:
        return float(best_match), 0.0, 0.0, best_ans_region

    if anchor_region.region_id == best_ans_region.region_id:
        return float(best_match), 1.0, 1.0, best_ans_region

    ax, ay = anchor_region.box.center
    bx, by = best_ans_region.box.center
    dist = float(np.hypot(bx - ax, by - ay))
    proximity = float(np.exp(-dist / proximity_scale_px))

    same_row = abs(ay - by) <= alignment_tolerance_px
    same_col = abs(ax - bx) <= alignment_tolerance_px or abs(
        anchor_region.box.x1 - best_ans_region.box.x1
    ) <= alignment_tolerance_px
    aligned = 1.0 if (same_row or same_col) else 0.0

    return float(best_match), proximity, aligned, best_ans_region
