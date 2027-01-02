from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from trustdoc.ocr.alignment import normalized_levenshtein_similarity
from trustdoc.qa.funsd_qa import clean_question_label
from trustdoc.qa.metrics import normalize_qa_answer
from trustdoc.retrieval.retrievers import tokenize_for_retrieval
from trustdoc.schemas.document import DocumentQualityMetrics
from trustdoc.schemas.qa import DocumentRegion, QAExample, QAPrediction
from trustdoc.schemas.trustworthiness import VerificationSignals
from trustdoc.verification.nli import (
    NLIVerifier,
    build_structured_verification_premise,
    build_verification_hypothesis,
    build_verification_premise,
)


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


def extract_verification_signals_batch(
    examples: Sequence[QAExample],
    predictions: Sequence[QAPrediction],
    regions_by_doc: Mapping[str, Sequence[DocumentRegion]],
    quality_by_doc: Mapping[str, DocumentQualityMetrics],
    nli_verifier: NLIVerifier,
    batch_size: int = 16,
    structured_premise: bool = False,
) -> tuple[pd.DataFrame, list[VerificationSignals]]:
    """Compute all 14 grounding, NLI, and quality verification signals for QA predictions."""
    preds_by_id = {p.example_id: p for p in predictions}
    premises_hypotheses: list[tuple[str, str]] = []
    pair_indices: list[int] = []
    partial: list[dict[str, float]] = []

    for idx, ex in enumerate(examples):
        pred = preds_by_id[ex.example_id]
        regions = regions_by_doc[ex.document_id]
        qual = quality_by_doc[ex.document_id]

        q_tok_cov, q_char_sim, anchor_reg = compute_question_grounding_signals(
            ex.question_text_raw,
            regions,
        )
        ans_match, prox, aligned, ans_reg = compute_answer_grounding_signals(
            pred.predicted_answer,
            anchor_reg,
            regions,
        )

        has_ans = 1.0 if pred.predicted_answer.strip() else 0.0
        margin_sig = (
            float(1.0 / (1.0 + np.exp(-pred.score_margin)))
            if pred.score_margin is not None
            else pred.confidence
        )

        partial.append(
            {
                "raw_confidence": float(pred.confidence),
                "score_margin_sigmoid": margin_sig,
                "has_answer": has_ans,
                "question_token_coverage": q_tok_cov,
                "question_char_similarity": q_char_sim,
                "answer_region_match": ans_match,
                "qa_spatial_proximity": prox,
                "same_row_or_column": aligned,
                "nli_entailment": 0.0,
                "nli_contradiction": 0.0,
                "nli_support_margin": -1.0,
                "mean_ocr_confidence": float(qual.mean_ocr_confidence),
                "low_conf_ratio": float(qual.low_conf_ratio),
                "normalized_sharpness": float(min(1.0, qual.laplacian_variance / 5000.0)),
            }
        )

        if has_ans > 0.5:
            premise = (
                build_structured_verification_premise(anchor_reg, ans_reg, regions)
                if structured_premise
                else build_verification_premise(anchor_reg, ans_reg, regions)
            )
            hypothesis = build_verification_hypothesis(ex.question, pred.predicted_answer)
            premises_hypotheses.append((premise, hypothesis))
            pair_indices.append(idx)

    nli_scores = nli_verifier.score_pairs(premises_hypotheses, batch_size=batch_size)
    for idx, (entail, contra) in zip(pair_indices, nli_scores, strict=True):
        partial[idx]["nli_entailment"] = entail
        partial[idx]["nli_contradiction"] = contra
        partial[idx]["nli_support_margin"] = entail - contra

    signals_objs = [VerificationSignals(**row) for row in partial]
    df = pd.DataFrame([s.model_dump() for s in signals_objs])
    return df, signals_objs
