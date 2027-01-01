import pytest
from pydantic import ValidationError

from trustdoc.schemas import (
    ClassificationMetrics,
    ReliabilityMetrics,
    SeedAggregate,
)


def test_classification_metrics_valid():
    metrics = ClassificationMetrics(
        samples=100,
        loss=0.5,
        accuracy=0.8,
        macro_precision=0.75,
        macro_recall=0.72,
        macro_f1=0.73,
        weighted_f1=0.79,
        parameters=3556,
    )
    assert metrics.samples == 100
    assert metrics.parameters == 3556


def test_classification_metrics_rejects_extra_fields():
    with pytest.raises(ValidationError):
        ClassificationMetrics(
            samples=10,
            loss=0.1,
            accuracy=0.9,
            macro_precision=0.9,
            macro_recall=0.9,
            macro_f1=0.9,
            weighted_f1=0.9,
            unknown=123,  # type: ignore[call-arg]
        )


def test_reliability_metrics_bounds():
    with pytest.raises(ValidationError):
        ReliabilityMetrics(
            samples=10,
            ece_10_bins=1.5,
            multiclass_brier_score=0.2,
            nll=0.3,
            aurc=0.1,
            mean_confidence=0.8,
            accuracy=0.8,
            high_confidence_predictions=5,
            high_confidence_errors=1,
        )


def test_seed_aggregate_valid():
    agg = SeedAggregate(n=5, mean=0.7, std=0.02, min=0.68, max=0.73)
    assert agg.n == 5
    assert agg.std >= 0.0
