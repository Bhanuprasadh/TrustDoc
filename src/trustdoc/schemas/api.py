from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from trustdoc.schemas.document import BoundingBox, DocumentQualityMetrics, OCRLine
from trustdoc.schemas.evaluation import DecisionOutcome
from trustdoc.schemas.trustworthiness import VerificationSignals

DocumentStatus = Literal["pending", "processing", "ready", "failed"]


class HealthResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["ok"] = "ok"
    estimator_loaded: bool
    tau_low: float
    tau_high: float
    database_backend: str
    device: str


class DocumentPageSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    page_number: int = Field(ge=1)
    width: int = Field(ge=0)
    height: int = Field(ge=0)
    ocr_line_count: int = Field(ge=0)
    mean_ocr_confidence: float = Field(ge=0.0, le=1.0)
    low_conf_ratio: float = Field(ge=0.0, le=1.0)
    laplacian_variance: float = Field(ge=0.0)
    contrast_std: float = Field(ge=0.0)
    ocr_runtime_seconds: float = Field(ge=0.0)
    image_url: str


class DocumentSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    filename: str
    source_type: str
    content_type: str
    status: DocumentStatus
    error_message: str | None = None
    page_count: int = Field(ge=0)
    created_at: str
    updated_at: str
    mean_ocr_confidence: float | None = None
    low_conf_ratio: float | None = None
    ocr_line_count: int = 0
    query_count: int = 0


class DocumentPageOCRResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: str
    page_number: int = Field(ge=1)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    lines: list[OCRLine]
    quality: DocumentQualityMetrics
    image_url: str
    key_value_pairs: list[dict[str, Any]] = Field(default_factory=list)


class QARequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=500)
    page_number: int | None = Field(default=None, ge=1)
    tau_low: float | None = Field(default=None, ge=0.0, le=1.0)
    tau_high: float | None = Field(default=None, ge=0.0, le=1.0)


class QAResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query_id: str
    document_id: str
    page_number: int = Field(ge=1)
    question: str
    predicted_answer: str
    conversational_reply: str = ""
    raw_confidence: float = Field(ge=0.0, le=1.0)
    reliability_score: float = Field(ge=0.0, le=1.0)
    decision: DecisionOutcome
    tau_low: float = Field(ge=0.0, le=1.0)
    tau_high: float = Field(ge=0.0, le=1.0)
    anchor_box: BoundingBox | None = None
    answer_box: BoundingBox | None = None
    evidence_premise: str = ""
    signals: VerificationSignals
    reasons: list[str] = Field(default_factory=list)
    quality: DocumentQualityMetrics
    stage_latencies_ms: dict[str, float] = Field(default_factory=dict)
    created_at: str


class DocumentDetailResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document: DocumentSummary
    pages: list[DocumentPageSummary]
    qa_history: list[QAResponse]


class ExperimentOverviewResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    generated_from: str
    ocr_benchmarks: list[dict[str, Any]]
    entity_validation: list[dict[str, Any]]
    entity_held_out_test: list[dict[str, Any]]
    qa_validation: list[dict[str, Any]]
    qa_held_out_test: list[dict[str, Any]]
    selective_validation_oracle: list[dict[str, Any]]
    selective_validation_rapidocr: list[dict[str, Any]]
    selective_test_oracle: list[dict[str, Any]]
    selective_test_rapidocr: list[dict[str, Any]]
    risk_coverage_curves_test_rapidocr: dict[str, list[dict[str, float]]]
    risk_coverage_curves_test_oracle: dict[str, list[dict[str, float]]]
    policy_3way_test_oracle: dict[str, Any]
    policy_3way_test_rapidocr: dict[str, Any]
    lora_efficiency: list[dict[str, Any]]
    degradation_benchmark: list[dict[str, Any]]
    error_analysis_summary: dict[str, Any]
    conformal_risk_audit: list[dict[str, Any]] = Field(default_factory=list)
    ood_transfer_metrics: dict[str, list[dict[str, Any]]] = Field(default_factory=dict)
