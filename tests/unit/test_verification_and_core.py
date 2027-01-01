import numpy as np
import pandas as pd
import pytest

from trustdoc.core import (
    ALL_SIGNAL_COLUMNS,
    TemperatureScaler,
    apply_selective_policy,
    compute_predictive_uncertainty,
    evaluate_qa_reliability,
    explain_signals,
    fit_predict_oof_reliability,
    probabilities_to_logits,
)
from trustdoc.schemas import (
    BoundingBox,
    DocumentRegion,
    QAExample,
    QAPrediction,
    VerificationSignals,
)
from trustdoc.verification import (
    NLIVerifier,
    build_verification_hypothesis,
    build_verification_premise,
    compute_answer_grounding_signals,
    compute_question_grounding_signals,
)


def test_evidence_grounding_and_nli_verifier():
    regions = [
        DocumentRegion(
            region_id="r1",
            document_id="d1",
            text="Invoice Date:",
            box=BoundingBox(x1=20, y1=40, x2=120, y2=60),
            source="oracle",
        ),
        DocumentRegion(
            region_id="r2",
            document_id="d1",
            text="12/05/2025",
            box=BoundingBox(x1=140, y1=40, x2=240, y2=60),
            source="oracle",
        ),
        DocumentRegion(
            region_id="r3",
            document_id="d1",
            text="Footer note",
            box=BoundingBox(x1=20, y1=250, x2=150, y2=270),
            source="oracle",
        ),
    ]

    q_tok, q_char, anchor = compute_question_grounding_signals("Invoice Date:", regions)
    assert q_tok == pytest.approx(1.0)
    assert q_char == pytest.approx(1.0)
    assert anchor is not None and anchor.region_id == "r1"

    ans_match, prox, aligned, ans_reg = compute_answer_grounding_signals(
        "12/05/2025", anchor, regions
    )
    assert ans_match == pytest.approx(1.0)
    assert prox > 0.5
    assert aligned == pytest.approx(1.0)
    assert ans_reg is not None and ans_reg.region_id == "r2"

    # Unanswerable query absent from page
    u_tok, u_char, _ = compute_question_grounding_signals("Author Signature:", regions)
    assert u_tok == pytest.approx(0.0)
    assert u_char < 0.4

    premise = build_verification_premise(anchor, ans_reg, regions)
    hyp = build_verification_hypothesis("What is the Invoice Date?", "12/05/2025")
    assert "Invoice Date:" in premise and "12/05/2025" in hyp

    verifier = NLIVerifier(score_callable=lambda pairs: [(0.9, 0.05) for _ in pairs])
    scores = verifier.score_pairs([(premise, hyp)])
    assert scores == [(0.9, 0.05)]


def test_temperature_scaling_and_uncertainty():
    probs = np.array([[0.9, 0.05, 0.05], [0.4, 0.35, 0.25]])
    unc = compute_predictive_uncertainty(probs)
    assert unc["max_prob"][0] == pytest.approx(0.9)
    assert unc["margin"][0] > unc["margin"][1]
    assert unc["normalized_entropy"][1] > unc["normalized_entropy"][0]

    # Overconfident logits on wrong labels -> temperature > 1.0 reduces NLL
    logits = np.array([[5.0, 0.0], [5.0, 0.0], [0.0, 5.0], [5.0, 0.0]])
    targets = np.array([0, 1, 1, 0])
    scaler = TemperatureScaler().fit(logits, targets)
    assert scaler.temperature > 1.0
    calibrated = scaler.predict_proba(logits)
    assert calibrated.shape == (4, 2)
    np.testing.assert_allclose(calibrated.sum(axis=1), 1.0, atol=1e-6)
    assert probabilities_to_logits(probs).shape == probs.shape


def test_oof_reliability_policy_and_evaluation():
    rng = np.random.default_rng(42)
    n = 40
    docs = [f"doc_{i // 4}" for i in range(n)]
    y = np.array([1 if i % 2 == 0 else 0 for i in range(n)])

    rows = []
    examples = []
    preds = []
    for i in range(n):
        is_pos = y[i] == 1
        sig = VerificationSignals(
            raw_confidence=0.85 if is_pos else 0.70,
            score_margin_sigmoid=0.8 if is_pos else 0.55,
            has_answer=1.0,
            question_token_coverage=0.9 if is_pos else float(rng.uniform(0.0, 0.3)),
            question_char_similarity=0.9 if is_pos else 0.25,
            answer_region_match=1.0 if is_pos else 0.5,
            qa_spatial_proximity=0.85 if is_pos else 0.15,
            same_row_or_column=1.0 if is_pos else 0.0,
            nli_entailment=0.85 if is_pos else 0.15,
            nli_contradiction=0.05 if is_pos else 0.65,
            nli_support_margin=0.80 if is_pos else -0.50,
            mean_ocr_confidence=0.95,
            low_conf_ratio=0.02,
            normalized_sharpness=0.8,
        )
        rows.append(sig.model_dump())
        ex_id = f"ex_{i}"
        examples.append(
            QAExample(
                example_id=ex_id,
                document_id=docs[i],
                question="What is X?",
                question_text_raw="X:",
                answers=["val"] if is_pos else [],
                is_answerable=is_pos,
            )
        )
        preds.append(
            QAPrediction(
                example_id=ex_id,
                document_id=docs[i],
                question="What is X?",
                predicted_answer="val" if is_pos else "wrong",
                confidence=sig.raw_confidence,
                latency_ms=1.0,
            )
        )

    df = pd.DataFrame(rows)
    oof, coefs = fit_predict_oof_reliability(
        df, y, docs, feature_columns=ALL_SIGNAL_COLUMNS, n_splits=5
    )
    assert len(oof) == n
    assert set(coefs) == set(ALL_SIGNAL_COLUMNS)
    assert oof[y == 1].mean() > oof[y == 0].mean()

    metrics = evaluate_qa_reliability(examples, preds, oof, y, target_coverages=(0.5,))
    assert metrics["answerable_detection_auroc"] > 0.9
    assert metrics["risk_at_cov_50"] == pytest.approx(0.0)
    assert metrics["selective_aurc"] < 0.2

    assert apply_selective_policy(0.8, True) == "ANSWER"
    assert apply_selective_policy(0.5, True) == "REVIEW"
    assert apply_selective_policy(0.2, True) == "ABSTAIN"
    assert apply_selective_policy(0.9, False) == "ABSTAIN"

    bad_sig = VerificationSignals(**rows[1])
    reasons = explain_signals(bad_sig)
    assert "weak_question_grounding" in reasons
    assert "weak_nli_evidence_support" in reasons
