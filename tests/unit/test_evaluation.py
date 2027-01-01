import json

import numpy as np
import pytest

from trustdoc.evaluation import (
    aggregate_seed_metrics,
    build_prediction_frame,
    compute_aurc,
    compute_classification_metrics,
    compute_ece,
    compute_multiclass_brier,
    compute_nll,
    compute_reliability_summary,
    compute_risk_coverage,
    risk_at_target_coverage,
    save_classification_artifacts,
    save_reliability_artifacts,
)


def test_perfect_predictions_metrics():
    y = np.array([0, 1, 2, 3])
    probs = np.eye(4, dtype=np.float64)

    metrics, report, matrix = compute_classification_metrics(y, probs)
    assert metrics.accuracy == pytest.approx(1.0)
    assert metrics.macro_f1 == pytest.approx(1.0)
    assert metrics.loss < 1e-10
    assert matrix.shape == (4, 4)
    assert np.trace(matrix) == 4
    assert report["header"]["f1-score"] == pytest.approx(1.0)

    ece, bins = compute_ece(y, probs, n_bins=10)
    assert ece == pytest.approx(0.0)
    assert int(bins["count"].sum()) == 4
    assert compute_multiclass_brier(y, probs) == pytest.approx(0.0)
    assert compute_nll(y, probs) < 1e-10
    assert compute_aurc(y, probs) == pytest.approx(0.0)


def test_known_calibration_and_brier():
    y = np.array([0, 1])
    probs = np.array([[0.8, 0.2], [0.8, 0.2]])

    # Sample 0 is correct (conf=0.8), sample 1 is wrong (conf=0.8) -> bin acc=0.5
    ece, bins = compute_ece(y, probs, n_bins=10)
    assert len(bins) == 1
    assert ece == pytest.approx(0.3)

    # Brier: ((0.8-1)^2 + (0.2-0)^2 + (0.8-0)^2 + (0.2-1)^2) / 2 = (0.08 + 1.28)/2 = 0.68
    brier = compute_multiclass_brier(y, probs)
    assert brier == pytest.approx(0.68)


def test_aurc_prefers_confident_correct_ranking():
    y = np.array([0, 0, 1, 1])
    # Better ranking: correct predictions have higher confidence than wrong ones
    good_probs = np.array(
        [
            [0.95, 0.05],
            [0.90, 0.10],
            [0.60, 0.40],  # wrong
            [0.55, 0.45],  # wrong
        ]
    )
    # Worse ranking: wrong predictions have highest confidence
    bad_probs = np.array(
        [
            [0.60, 0.40],  # correct
            [0.55, 0.45],  # correct
            [0.95, 0.05],  # wrong
            [0.90, 0.10],  # wrong
        ]
    )
    assert compute_aurc(y, good_probs) < compute_aurc(y, bad_probs)


def test_risk_coverage_and_target_lookup():
    y = np.array([0, 0, 1, 1])
    probs = np.array(
        [
            [0.95, 0.05],
            [0.85, 0.15],
            [0.30, 0.70],
            [0.65, 0.35],  # wrong, conf=0.65
        ]
    )
    rc = compute_risk_coverage(y, probs)
    assert len(rc) == 101
    # At coverage >= 0.75 (3 highest-confidence items are all correct), risk should be 0.0
    risk_75 = risk_at_target_coverage(rc, 0.75)
    assert risk_75 == pytest.approx(0.0)
    # At full coverage 1.0, 1 of 4 is wrong -> risk 0.25
    risk_100 = risk_at_target_coverage(rc, 1.0)
    assert risk_100 == pytest.approx(0.25)


def test_invalid_inputs_raise():
    y = np.array([0, 1])
    with pytest.raises(ValueError):
        compute_nll(y, np.array([[0.5, 0.5]]))  # length mismatch
    with pytest.raises(ValueError):
        compute_nll(y, np.array([[0.8, 0.8], [0.5, 0.5]]))  # does not sum to 1
    with pytest.raises(ValueError):
        compute_ece(y, np.array([[0.5, 0.5], [0.5, 0.5]]), n_bins=0)
    with pytest.raises(ValueError):
        risk_at_target_coverage(compute_risk_coverage(y, np.eye(2)), 0.0)


def test_build_frame_and_save_artifacts(tmp_path):
    y = np.array([0, 1, 2, 3])
    probs = np.array(
        [
            [0.92, 0.03, 0.03, 0.02],
            [0.10, 0.70, 0.10, 0.10],
            [0.05, 0.91, 0.02, 0.02],  # high-conf error
            [0.10, 0.10, 0.10, 0.70],
        ]
    )
    cls_metrics, report, matrix = compute_classification_metrics(y, probs, parameters=42)
    frame = build_prediction_frame(
        y,
        probs,
        document_ids=["d1", "d1", "d2", "d2"],
        entity_ids=[0, 1, 0, 1],
    )
    save_classification_artifacts(
        tmp_path,
        cls_metrics,
        report,
        matrix,
        frame,
        ("header", "question", "answer", "other"),
        generate_plots=True,
    )

    rel_metrics, bins, rc = compute_reliability_summary(y, probs)
    assert rel_metrics.high_confidence_predictions == 2
    assert rel_metrics.high_confidence_errors == 1
    save_reliability_artifacts(tmp_path, rel_metrics, bins, rc, generate_plots=True)

    eval_payload = json.loads((tmp_path / "evaluation.json").read_text())
    rel_payload = json.loads((tmp_path / "reliability.json").read_text())
    assert eval_payload["parameters"] == 42
    assert rel_payload["high_confidence_errors"] == 1
    assert (tmp_path / "figures" / "confusion_matrix.png").is_file()
    assert (tmp_path / "figures" / "reliability_diagram.png").is_file()
    assert (tmp_path / "figures" / "risk_coverage.png").is_file()


def test_aggregate_seed_metrics():
    agg = aggregate_seed_metrics(
        [
            {"acc": 0.70, "f1": 0.60},
            {"acc": 0.74, "f1": 0.64},
        ]
    )
    assert agg["acc"].n == 2
    assert agg["acc"].mean == pytest.approx(0.72)
    assert agg["acc"].std == pytest.approx(np.std([0.70, 0.74], ddof=1))
    assert agg["f1"].min == pytest.approx(0.60)
    assert agg["f1"].max == pytest.approx(0.64)

    with pytest.raises(ValueError):
        aggregate_seed_metrics([])
