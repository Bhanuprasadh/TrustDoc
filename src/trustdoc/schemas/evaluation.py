from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

DecisionOutcome = Literal["ANSWER", "REVIEW", "ABSTAIN"]


class ClassificationMetrics(BaseModel):
    """Structured classification evaluation summary."""

    model_config = ConfigDict(extra="forbid")

    samples: int = Field(gt=0)
    loss: float = Field(ge=0.0)
    accuracy: float = Field(ge=0.0, le=1.0)
    macro_precision: float = Field(ge=0.0, le=1.0)
    macro_recall: float = Field(ge=0.0, le=1.0)
    macro_f1: float = Field(ge=0.0, le=1.0)
    weighted_f1: float = Field(ge=0.0, le=1.0)
    parameters: int | None = Field(default=None, ge=0)


class ReliabilityMetrics(BaseModel):
    """Structured calibration and selective-prediction summary."""

    model_config = ConfigDict(extra="forbid")

    samples: int = Field(gt=0)
    ece_10_bins: float = Field(ge=0.0, le=1.0)
    multiclass_brier_score: float = Field(ge=0.0)
    nll: float = Field(ge=0.0)
    aurc: float = Field(ge=0.0, le=1.0)
    mean_confidence: float = Field(ge=0.0, le=1.0)
    accuracy: float = Field(ge=0.0, le=1.0)
    high_confidence_predictions: int = Field(ge=0)
    high_confidence_errors: int = Field(ge=0)


class SeedAggregate(BaseModel):
    """Summary statistics across multiple random seeds."""

    model_config = ConfigDict(extra="forbid")

    n: int = Field(gt=0)
    mean: float
    std: float = Field(ge=0.0)
    min: float
    max: float
