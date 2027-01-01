from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from trustdoc.evaluation.calibration import (
    compute_ece,
    compute_multiclass_brier,
    compute_nll,
)
from trustdoc.evaluation.selective import compute_aurc, risk_at_target_coverage
from trustdoc.qa.metrics import anls_score
from trustdoc.schemas.evaluation import DecisionOutcome
from trustdoc.schemas.qa import QAExample, QAPrediction
from trustdoc.schemas.trustworthiness import VerificationSignals

SIGNAL_GROUPS: dict[str, tuple[str, ...]] = {
    "base_uncertainty": ("raw_confidence", "score_margin_sigmoid", "has_answer"),
    "evidence_relevance": (
        "question_token_coverage",
        "question_char_similarity",
        "answer_region_match",
    ),
    "spatial_grounding": ("qa_spatial_proximity", "same_row_or_column"),
    "nli_consistency": ("nli_entailment", "nli_contradiction", "nli_support_margin"),
    "document_quality": (
        "mean_ocr_confidence",
        "low_conf_ratio",
        "normalized_sharpness",
    ),
}

ALL_SIGNAL_COLUMNS: tuple[str, ...] = tuple(
    col for cols in SIGNAL_GROUPS.values() for col in cols
)


class MultiSignalReliabilityEstimator:
    """Calibrated logistic reliability estimator over multi-signal verification features."""

    def __init__(self, feature_columns: Sequence[str] = ALL_SIGNAL_COLUMNS, c: float = 1.0):
        self.feature_columns = list(feature_columns)
        self.c = c
        self.scaler = StandardScaler()
        self.classifier = LogisticRegression(C=c, max_iter=1000, random_state=42)

    def fit(self, df: pd.DataFrame, targets: np.ndarray) -> "MultiSignalReliabilityEstimator":
        x = df[self.feature_columns].to_numpy(dtype=np.float64)
        x_scaled = self.scaler.fit_transform(x)
        self.classifier.fit(x_scaled, targets)
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        x = df[self.feature_columns].to_numpy(dtype=np.float64)
        x_scaled = self.scaler.transform(x)
        return self.classifier.predict_proba(x_scaled)[:, 1]

    def coefficients(self) -> dict[str, float]:
        return {
            name: float(coef)
            for name, coef in zip(
                self.feature_columns,
                self.classifier.coef_[0],
                strict=True,
            )
        }


def fit_predict_oof_reliability(
    features_df: pd.DataFrame,
    targets: np.ndarray,
    document_ids: Sequence[str],
    feature_columns: Sequence[str] = ALL_SIGNAL_COLUMNS,
    n_splits: int = 5,
    c: float = 1.0,
) -> tuple[np.ndarray, dict[str, float]]:
    """Run GroupKFold out-of-fold calibration grouped by document_id (zero leakage)."""
    groups = np.asarray(list(document_ids))
    unique_docs = len(np.unique(groups))
    splits = min(n_splits, unique_docs)
    if splits < 2:
        raise ValueError("At least 2 distinct documents are required for GroupKFold")

    gkf = GroupKFold(n_splits=splits)
    oof_scores = np.zeros(len(features_df), dtype=np.float64)
    coef_accum: dict[str, list[float]] = {col: [] for col in feature_columns}

    for train_idx, val_idx in gkf.split(features_df, targets, groups=groups):
        estimator = MultiSignalReliabilityEstimator(feature_columns=feature_columns, c=c)
        estimator.fit(features_df.iloc[train_idx], targets[train_idx])
        oof_scores[val_idx] = estimator.predict_proba(features_df.iloc[val_idx])
        for col, coef in estimator.coefficients().items():
            coef_accum[col].append(coef)

    mean_coefs = {col: float(np.mean(vals)) for col, vals in coef_accum.items()}
    return np.clip(oof_scores, 0.0, 1.0), mean_coefs


def explain_signals(signals: VerificationSignals) -> list[str]:
    """Produce human-readable reliability diagnostic tags for a prediction."""
    reasons: list[str] = []
    if signals.has_answer < 0.5:
        reasons.append("empty_model_output")
    if signals.question_token_coverage < 0.4 and signals.question_char_similarity < 0.5:
        reasons.append("weak_question_grounding")
    if signals.answer_region_match < 0.5:
        reasons.append("weak_answer_region_match")
    if signals.qa_spatial_proximity < 0.35:
        reasons.append("poor_spatial_proximity")
    if signals.nli_support_margin < 0.0:
        reasons.append("weak_nli_evidence_support")
    if signals.low_conf_ratio > 0.15 or signals.mean_ocr_confidence < 0.85:
        reasons.append("degraded_ocr_quality")
    if signals.normalized_sharpness < 0.2:
        reasons.append("low_image_sharpness")
    return reasons


def apply_selective_policy(
    reliability_score: float,
    has_answer: bool,
    tau_low: float = 0.35,
    tau_high: float = 0.65,
) -> DecisionOutcome:
    """Assign 3-way selective decision (ANSWER, REVIEW, or ABSTAIN)."""
    if not has_answer or reliability_score < tau_low:
        return "ABSTAIN"
    if reliability_score < tau_high:
        return "REVIEW"
    return "ANSWER"


def evaluate_qa_reliability(
    examples: Sequence[QAExample],
    predictions: Sequence[QAPrediction],
    reliability_scores: np.ndarray,
    correctness_labels: np.ndarray,
    target_coverages: Sequence[float] = (0.3, 0.5, 0.7, 0.8),
) -> dict[str, float]:
    """Evaluate selective QA calibration, AURC, matched-coverage ANLS, and abstention."""
    scores = np.clip(np.asarray(reliability_scores, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    probs_2d = np.column_stack([1.0 - scores, scores])
    y_bin = np.asarray(correctness_labels, dtype=np.int64)

    # Note: for binary reliability scoring, predicted positive = score >= 0.5;
    # for AURC/risk-coverage over confidence, we rank by `scores` (probability of valid answer).
    ece, _ = compute_ece(y_bin, probs_2d, n_bins=10)
    brier = compute_multiclass_brier(y_bin, probs_2d) / 2.0  # standard binary Brier in [0, 1]
    nll = compute_nll(y_bin, probs_2d)

    # AURC over reliability ranking: sort descending by `scores`
    order = np.argsort(-scores, kind="mergesort")
    sorted_errors = (1.0 - y_bin[order]).astype(np.float64)
    n = len(y_bin)
    risks = np.cumsum(sorted_errors) / np.arange(1, n + 1, dtype=np.float64)
    aurc_reliability = float(np.mean(risks))

    # Standard confidence AURC (when model predicts class 1 when score >= 0.5)
    _ = compute_aurc(y_bin, probs_2d)

    preds_by_id = {p.example_id: p for p in predictions}
    is_ans_mask = np.asarray([ex.is_answerable for ex in examples], dtype=bool)
    auroc_unans = float(roc_auc_score(is_ans_mask.astype(np.int64), scores))

    # Compute risk-coverage curve directly ranked by `scores` across 101 thresholds
    thresholds = np.linspace(0.0, 1.0, 101)
    rc_rows = []
    for thr in thresholds:
        accepted = scores >= thr
        cnt = int(accepted.sum())
        cov = cnt / n
        risk = float(1.0 - y_bin[accepted].mean()) if cnt else np.nan
        rc_rows.append({"threshold": thr, "coverage": cov, "selective_risk": risk})
    rc_df = pd.DataFrame(rc_rows)

    anls_per_query = np.asarray(
        [
            anls_score(preds_by_id[ex.example_id].predicted_answer, ex.answers)
            if ex.is_answerable
            else 0.0
            for ex in examples
        ],
        dtype=np.float64,
    )

    metrics: dict[str, float] = {
        "reliability_ece": ece,
        "reliability_brier": brier,
        "reliability_nll": nll,
        "selective_aurc": aurc_reliability,
        "answerable_detection_auroc": auroc_unans,
    }

    for cov in target_coverages:
        risk_val = risk_at_target_coverage(rc_df, cov)
        if risk_val is not None:
            metrics[f"risk_at_cov_{int(cov * 100)}"] = risk_val

        # Also measure unsupported rate & answerable ANLS at the threshold achieving `cov`
        eligible = rc_df.dropna(subset=["selective_risk"])
        eligible = eligible.loc[eligible["coverage"] >= cov]
        if not eligible.empty:
            thr = float(eligible.sort_values(["coverage", "threshold"], ascending=[True, False]).iloc[0]["threshold"])
            accepted = scores >= thr
            unans_accepted = accepted & (~is_ans_mask)
            ans_accepted = accepted & is_ans_mask
            metrics[f"unsupported_at_cov_{int(cov * 100)}"] = (
                float(unans_accepted.sum() / (~is_ans_mask).sum())
                if (~is_ans_mask).sum()
                else 0.0
            )
            metrics[f"answerable_anls_at_cov_{int(cov * 100)}"] = (
                float(anls_per_query[ans_accepted].mean()) if ans_accepted.sum() else 0.0
            )

    return metrics
