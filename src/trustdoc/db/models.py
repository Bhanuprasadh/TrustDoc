from datetime import UTC, datetime

from sqlalchemy import DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utc_now() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    """SQLAlchemy declarative base for TrustDoc application persistence."""


class DocumentRecord(Base):
    """Stored uploaded or sample document metadata and processing lifecycle status."""

    __tablename__ = "documents"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    source_type: Mapped[str] = mapped_column(String(32), nullable=False)
    content_type: Mapped[str] = mapped_column(String(128), nullable=False)
    file_path: Mapped[str] = mapped_column(String(512), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="pending")
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    page_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now, onupdate=utc_now
    )

    pages: Mapped[list["DocumentPageRecord"]] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
        order_by="DocumentPageRecord.page_number",
    )
    qa_history: Mapped[list["QAHistoryRecord"]] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
        order_by="QAHistoryRecord.created_at.desc()",
    )


class DocumentPageRecord(Base):
    """Per-page rendered PNG path and cached RapidOCR/image-quality metrics."""

    __tablename__ = "document_pages"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    document_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True
    )
    page_number: Mapped[int] = mapped_column(Integer, nullable=False)
    image_path: Mapped[str] = mapped_column(String(512), nullable=False)
    ocr_json_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    width: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    height: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    ocr_line_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    mean_ocr_confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    low_conf_ratio: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    laplacian_variance: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    contrast_std: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    ocr_runtime_seconds: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)

    document: Mapped[DocumentRecord] = relationship(back_populates="pages")


class QAHistoryRecord(Base):
    """Executed query with calibrated TrustDoc response serialized for auditability."""

    __tablename__ = "qa_history"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    document_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True
    )
    page_number: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    question: Mapped[str] = mapped_column(Text, nullable=False)
    predicted_answer: Mapped[str] = mapped_column(Text, nullable=False)
    decision: Mapped[str] = mapped_column(String(16), nullable=False)
    raw_confidence: Mapped[float] = mapped_column(Float, nullable=False)
    reliability_score: Mapped[float] = mapped_column(Float, nullable=False)
    tau_low: Mapped[float] = mapped_column(Float, nullable=False)
    tau_high: Mapped[float] = mapped_column(Float, nullable=False)
    response_json: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now
    )

    document: Mapped[DocumentRecord] = relationship(back_populates="qa_history")
