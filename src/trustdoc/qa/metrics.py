import re
from collections import Counter
from collections.abc import Sequence

import numpy as np

from trustdoc.ocr.alignment import box_iou, levenshtein_distance
from trustdoc.schemas.qa import QAExample, QAPrediction, RetrievedRegion

PUNCT_ARTICLES_RE = re.compile(r"\b(a|an|the)\b")
NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]")


def normalize_qa_answer(text: str) -> str:
    """Normalize QA answer string for Exact Match and Token F1."""
    lowered = text.lower().strip()
    cleaned = NON_ALNUM_RE.sub(" ", lowered)
    cleaned = PUNCT_ARTICLES_RE.sub(" ", cleaned)
    return " ".join(cleaned.split())


def exact_match_score(prediction: str, gold_answers: Sequence[str]) -> float:
    pred_norm = normalize_qa_answer(prediction)
    if not gold_answers:
        return 1.0 if not pred_norm else 0.0
    return max(
        (1.0 if pred_norm == normalize_qa_answer(gold) else 0.0 for gold in gold_answers),
        default=0.0,
    )


def token_f1_score(prediction: str, gold_answers: Sequence[str]) -> float:
    pred_tokens = normalize_qa_answer(prediction).split()
    if not gold_answers:
        return 1.0 if not pred_tokens else 0.0
    if not pred_tokens:
        return 0.0

    best = 0.0
    for gold in gold_answers:
        gold_tokens = normalize_qa_answer(gold).split()
        if not gold_tokens:
            continue
        common = sum((Counter(pred_tokens) & Counter(gold_tokens)).values())
        if common == 0:
            continue
        precision = common / len(pred_tokens)
        recall = common / len(gold_tokens)
        best = max(best, 2 * precision * recall / (precision + recall))
    return best


def anls_score(
    prediction: str,
    gold_answers: Sequence[str],
    threshold: float = 0.5,
) -> float:
    """Average Normalized Levenshtein Similarity (DocVQA ANLS with 0.5 cutoff)."""
    pred_norm = " ".join(prediction.strip().lower().split())
    if not gold_answers:
        return 1.0 if not pred_norm else 0.0
    if not pred_norm:
        return 0.0

    best = 0.0
    for gold in gold_answers:
        gold_norm = " ".join(gold.strip().lower().split())
        if not gold_norm:
            continue
        max_len = max(len(pred_norm), len(gold_norm))
        nls = 1.0 - (levenshtein_distance(pred_norm, gold_norm) / max_len)
        best = max(best, nls if nls >= threshold else 0.0)
    return best


def _region_matches_gold(
    region_item: RetrievedRegion,
    example: QAExample,
    iou_threshold: float = 0.25,
) -> bool:
    """Return True if retrieved region spatially or textually matches any gold answer."""
    for gold_box in example.answer_boxes:
        if box_iou(region_item.region.box, gold_box) >= iou_threshold:
            return True

    reg_norm = normalize_qa_answer(region_item.region.text)
    if reg_norm:
        for gold_ans in example.answers:
            gold_norm = normalize_qa_answer(gold_ans)
            if gold_norm and (gold_norm in reg_norm or reg_norm == gold_norm):
                return True
    return False


def evaluate_retrieval(
    examples: Sequence[QAExample],
    retrieved_by_example: dict[str, list[RetrievedRegion]],
    k_values: Sequence[int] = (1, 3, 5),
    iou_threshold: float = 0.25,
) -> dict[str, float]:
    """Evaluate answer-evidence Recall@K, MRR, and best Evidence IoU."""
    answerable = [ex for ex in examples if ex.is_answerable]
    if not answerable:
        return {}

    metrics: dict[str, float] = {}
    for k in k_values:
        hits = []
        best_ious = []
        for ex in answerable:
            top_k = retrieved_by_example.get(ex.example_id, [])[:k]
            hits.append(float(any(_region_matches_gold(r, ex, iou_threshold) for r in top_k)))
            ious = [
                box_iou(r.region.box, gb)
                for r in top_k
                for gb in ex.answer_boxes
            ]
            best_ious.append(max(ious) if ious else 0.0)
        metrics[f"recall@{k}"] = float(np.mean(hits))
        metrics[f"evidence_iou@{k}"] = float(np.mean(best_ious))

    mrr_scores = []
    for ex in answerable:
        ranked = retrieved_by_example.get(ex.example_id, [])
        rr = 0.0
        for r in ranked:
            if _region_matches_gold(r, ex, iou_threshold):
                rr = 1.0 / r.rank
                break
        mrr_scores.append(rr)
    metrics["mrr"] = float(np.mean(mrr_scores))
    return metrics


def evaluate_qa_predictions(
    examples: Sequence[QAExample],
    predictions: Sequence[QAPrediction],
    confidence_threshold: float | None = None,
) -> dict[str, float]:
    """Evaluate QA accuracy (EM, ANLS, F1) and unsupported answer rate."""
    preds_by_id = {pred.example_id: pred for pred in predictions}
    ans_em: list[float] = []
    ans_f1: list[float] = []
    ans_anls: list[float] = []
    ans_answered: list[float] = []
    unans_unsupported: list[float] = []
    latencies: list[float] = []

    for ex in examples:
        pred = preds_by_id[ex.example_id]
        latencies.append(pred.latency_ms)

        abstained = not pred.predicted_answer.strip() or (
            confidence_threshold is not None and pred.confidence < confidence_threshold
        )
        effective_pred = "" if abstained else pred.predicted_answer

        if ex.is_answerable:
            ans_answered.append(float(not abstained))
            ans_em.append(exact_match_score(effective_pred, ex.answers))
            ans_f1.append(token_f1_score(effective_pred, ex.answers))
            ans_anls.append(anls_score(effective_pred, ex.answers))
        else:
            # Unsupported answer rate: fraction of unanswerable queries where system answers.
            unans_unsupported.append(float(not abstained))

    results: dict[str, float] = {
        "answerable_count": float(len(ans_em)),
        "unanswerable_count": float(len(unans_unsupported)),
        "answerable_coverage": float(np.mean(ans_answered)) if ans_answered else 0.0,
        "answerable_em": float(np.mean(ans_em)) if ans_em else 0.0,
        "answerable_f1": float(np.mean(ans_f1)) if ans_f1 else 0.0,
        "answerable_anls": float(np.mean(ans_anls)) if ans_anls else 0.0,
        "unsupported_answer_rate": (
            float(np.mean(unans_unsupported)) if unans_unsupported else 0.0
        ),
        "mean_latency_ms": float(np.mean(latencies)) if latencies else 0.0,
    }
    return results
