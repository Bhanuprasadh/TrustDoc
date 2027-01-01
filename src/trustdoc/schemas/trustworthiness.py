from pydantic import BaseModel, ConfigDict, Field

from trustdoc.schemas.evaluation import DecisionOutcome


class VerificationSignals(BaseModel):
    """Multi-signal evidence, grounding, NLI, and quality features for reliability estimation."""

    model_config = ConfigDict(extra="forbid")

    raw_confidence: float = Field(ge=0.0, le=1.0)
    score_margin_sigmoid: float = Field(ge=0.0, le=1.0)
    has_answer: float = Field(ge=0.0, le=1.0)

    question_token_coverage: float = Field(ge=0.0, le=1.0)
    question_char_similarity: float = Field(ge=0.0, le=1.0)
    answer_region_match: float = Field(ge=0.0, le=1.0)

    qa_spatial_proximity: float = Field(ge=0.0, le=1.0)
    same_row_or_column: float = Field(ge=0.0, le=1.0)

    nli_entailment: float = Field(ge=0.0, le=1.0)
    nli_contradiction: float = Field(ge=0.0, le=1.0)
    nli_support_margin: float = Field(ge=-1.0, le=1.0)

    mean_ocr_confidence: float = Field(ge=0.0, le=1.0)
    low_conf_ratio: float = Field(ge=0.0, le=1.0)
    normalized_sharpness: float = Field(ge=0.0, le=1.0)


class TrustDecisionRecord(BaseModel):
    """TrustDoc selective answering output with calibrated score and explanation."""

    model_config = ConfigDict(extra="forbid")

    example_id: str
    document_id: str
    predicted_answer: str
    raw_confidence: float = Field(ge=0.0, le=1.0)
    reliability_score: float = Field(ge=0.0, le=1.0)
    decision: DecisionOutcome
    signals: VerificationSignals
    reasons: list[str] = Field(default_factory=list)
