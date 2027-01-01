from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from trustdoc.schemas.document import BoundingBox


class DocumentRegion(BaseModel):
    """A text-bearing spatial region on a document page."""

    model_config = ConfigDict(extra="forbid")

    region_id: str
    document_id: str
    text: str
    box: BoundingBox
    source: Literal["oracle", "ocr"]
    ocr_confidence: float | None = Field(default=None, ge=0.0, le=1.0)


class QAExample(BaseModel):
    """Document QA benchmark item (answerable or unanswerable)."""

    model_config = ConfigDict(extra="forbid")

    example_id: str
    document_id: str
    question: str
    question_text_raw: str
    answers: list[str]
    is_answerable: bool
    question_box: BoundingBox | None = None
    answer_boxes: list[BoundingBox] = Field(default_factory=list)
    unanswerable_reason: str | None = None


class RetrievedRegion(BaseModel):
    """Ranked retrieved document region with similarity score."""

    model_config = ConfigDict(extra="forbid")

    region: DocumentRegion
    score: float
    rank: int = Field(ge=1)


class QAPrediction(BaseModel):
    """Model output for a single document QA query."""

    model_config = ConfigDict(extra="forbid")

    example_id: str
    document_id: str
    question: str
    predicted_answer: str
    confidence: float = Field(ge=0.0, le=1.0)
    score_margin: float | None = None
    retrieved_regions: list[RetrievedRegion] = Field(default_factory=list)
    evidence_text: str = ""
    latency_ms: float = Field(ge=0.0)
