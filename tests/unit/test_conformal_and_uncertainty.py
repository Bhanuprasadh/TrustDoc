import numpy as np
import pandas as pd
from torch import nn

from trustdoc.core.conformal import (
    SplitConformalRiskController,
    WeightedConformalRiskController,
    evaluate_conformal_threshold,
)
from trustdoc.core.reliability import ALL_SIGNAL_COLUMNS
from trustdoc.core.uncertainty_models import (
    NeuralReliabilityEstimator,
    predict_qa_with_mc_dropout,
)
from trustdoc.evaluation.statistics import mcnemar_test, paired_bootstrap_ci
from trustdoc.schemas.document import BoundingBox
from trustdoc.schemas.qa import DocumentRegion, QAExample, QAPrediction
from trustdoc.verification.nli import (
    build_structured_verification_premise,
    describe_spatial_relation,
)


def test_split_conformal_risk_control_bounds_hallucination_rate():
    rng = np.random.default_rng(42)
    n = 400
    is_ans = rng.random(n) > 0.35
    # Valid predictions correlate strongly with higher reliability scores
    is_valid = is_ans & (rng.random(n) > 0.15)
    scores = np.where(is_valid, rng.uniform(0.65, 0.99, n), rng.uniform(0.01, 0.60, n))
    losses = (~is_ans).astype(np.float64)

    cal_idx = slice(0, 200)
    eval_idx = slice(200, 400)

    crc = SplitConformalRiskController(mode="unconditional_hallucination")
    res = crc.calibrate(scores[cal_idx], losses[cal_idx], alpha=0.05)
    assert 0.0 <= res.threshold <= 1.0
    assert res.calibration_risk <= 0.05

    audit = evaluate_conformal_threshold(
        scores[eval_idx],
        is_valid[eval_idx],
        is_ans[eval_idx],
        threshold=res.threshold,
    )
    assert audit["uncond_hallucination_rate"] <= 0.06
    assert audit["valid_precision"] > 0.85

    rcps = SplitConformalRiskController(mode="selective_error_rcps", delta=0.1)
    rcps_res = rcps.calibrate(
        scores[cal_idx],
        (1.0 - is_valid[cal_idx].astype(np.float64)),
        alpha=0.25,
    )
    assert rcps_res.threshold >= 0.0


def test_neural_reliability_mlp_and_ensemble_fit_predict():
    rng = np.random.default_rng(7)
    rows = []
    targets = []
    for i in range(80):
        pos = i % 2 == 0
        rows.append(
            {
                col: float(np.clip((0.85 if pos else 0.2) + rng.normal(0, 0.08), 0.0, 1.0))
                for col in ALL_SIGNAL_COLUMNS
            }
        )
        targets.append(1 if pos else 0)
    df = pd.DataFrame(rows)
    y = np.asarray(targets, dtype=np.int64)

    ens = NeuralReliabilityEstimator(epochs=25, ensemble_size=3, seed=42).fit(df, y)
    probs, stds = ens.predict_proba_and_std(df)
    assert probs.shape == (80,)
    assert stds.shape == (80,)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert float(np.mean(probs[y == 1])) > float(np.mean(probs[y == 0]))


def test_mc_dropout_uncertainty_wrapper():
    class _DummyDropoutQA:
        def __init__(self):
            self.model = nn.Sequential(nn.Dropout(p=0.5), nn.Linear(4, 2))

        def predict(self, ex, retrieved, _w, _h):
            drop_active = self.model[0].training
            conf = float(0.8 + (0.05 if drop_active else 0.0))
            return QAPrediction(
                example_id=ex.example_id,
                document_id=ex.document_id,
                question=ex.question,
                predicted_answer="42",
                confidence=min(0.99, conf),
                score_margin=2.0,
                retrieved_regions=list(retrieved),
                latency_ms=1.0,
            )

    ex = QAExample(
        example_id="e1",
        document_id="d1",
        question="What is the code?",
        question_text_raw="code",
        answers=["42"],
        is_answerable=True,
    )
    pred, unc = predict_qa_with_mc_dropout(_DummyDropoutQA(), ex, [], 100, 100, n_passes=4)
    assert pred.predicted_answer == "42"
    assert unc.answer_agreement == 1.0
    assert 0.0 <= unc.entropy <= 1.0


def test_structured_verification_premise_and_statistics():
    q_reg = DocumentRegion(
        region_id="r1",
        document_id="d1",
        text="Fax Number:",
        box=BoundingBox(x1=20, y1=50, x2=120, y2=75),
        source="ocr",
        ocr_confidence=0.95,
    )
    a_reg = DocumentRegion(
        region_id="r2",
        document_id="d1",
        text="212-450-4785",
        box=BoundingBox(x1=150, y1=52, x2=270, y2=76),
        source="ocr",
        ocr_confidence=0.91,
    )
    rel = describe_spatial_relation(q_reg, a_reg)
    assert "right-adjacent on same row" in rel

    premise = build_structured_verification_premise(q_reg, a_reg, [q_reg, a_reg])
    assert "Fax Number:" in premise and "212-450-4785" in premise and "OCR confidence 0.91" in premise

    a = np.array([0, 0, 1, 0, 1, 0, 0, 0, 1, 0])
    b = np.array([1, 1, 1, 1, 1, 1, 0, 1, 1, 1])
    boot = paired_bootstrap_ci(a, b, n_resamples=300, seed=42)
    assert boot["diff_b_minus_a"] > 0.4
    assert boot["p_value"] < 0.05

    mc = mcnemar_test(a, b)
    assert mc["b_only"] == 6.0 and mc["a_only"] == 0.0 and mc["p_value"] < 0.05


def test_weighted_conformal_risk_control_under_covariate_shift():
    rng = np.random.default_rng(123)
    n_cal, n_tgt = 250, 200
    x_cal = rng.normal(loc=0.0, scale=1.0, size=(n_cal, 4))
    x_tgt = rng.normal(loc=1.2, scale=1.0, size=(n_tgt, 4))
    cal_ans = rng.random(n_cal) > 0.35
    cal_scores = np.where(cal_ans, rng.uniform(0.55, 0.99, n_cal), rng.uniform(0.01, 0.50, n_cal))
    cal_losses = (~cal_ans).astype(np.float64)

    wcrc = WeightedConformalRiskController(max_weight=5.0, min_weight=0.2)
    res = wcrc.calibrate_under_shift(cal_scores, cal_losses, x_cal, x_tgt, alpha=0.05)
    assert res.mode == "weighted_covariate_shift"
    assert 0.0 <= res.threshold <= 1.0
    assert res.calibration_risk <= 0.05

