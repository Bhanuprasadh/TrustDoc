from pydantic import BaseModel, ConfigDict, Field, model_validator


class BoundingBox(BaseModel):
    """Axis-aligned integer pixel bounding box (x1, y1, x2, y2)."""

    model_config = ConfigDict(extra="forbid")

    x1: int = Field(ge=0)
    y1: int = Field(ge=0)
    x2: int = Field(gt=0)
    y2: int = Field(gt=0)

    @model_validator(mode="after")
    def _validate_order(self) -> "BoundingBox":
        if self.x1 >= self.x2 or self.y1 >= self.y2:
            raise ValueError(f"Invalid bounding box ordering: {(self.x1, self.y1, self.x2, self.y2)}")
        return self

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1

    @property
    def area(self) -> int:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    def to_list(self) -> list[int]:
        return [self.x1, self.y1, self.x2, self.y2]


class OCRLine(BaseModel):
    """Single OCR-detected text line/span with confidence."""

    model_config = ConfigDict(extra="forbid")

    text: str
    box: BoundingBox
    confidence: float = Field(ge=0.0, le=1.0)


class DocumentQualityMetrics(BaseModel):
    """Image and OCR quality signals for a document page."""

    model_config = ConfigDict(extra="forbid")

    width: int = Field(gt=0)
    height: int = Field(gt=0)
    laplacian_variance: float = Field(ge=0.0)
    mean_intensity: float = Field(ge=0.0, le=255.0)
    contrast_std: float = Field(ge=0.0)
    foreground_ratio: float = Field(ge=0.0, le=1.0)
    ocr_line_count: int = Field(ge=0)
    mean_ocr_confidence: float = Field(ge=0.0, le=1.0)
    min_ocr_confidence: float = Field(ge=0.0, le=1.0)
    low_conf_ratio: float = Field(ge=0.0, le=1.0)


class OCRDocumentResult(BaseModel):
    """Complete OCR and quality extraction output for one document image."""

    model_config = ConfigDict(extra="forbid")

    document_id: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    lines: list[OCRLine]
    quality: DocumentQualityMetrics
    runtime_seconds: float = Field(ge=0.0)
