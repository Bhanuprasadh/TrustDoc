import json
import re
import shutil
import uuid
from pathlib import Path
from typing import cast

from PIL import Image, UnidentifiedImageError
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from trustdoc.db.models import (
    DocumentPageRecord,
    DocumentRecord,
    QAHistoryRecord,
    utc_now,
)
from trustdoc.ocr import extract_key_value_pairs, reconstruct_ocr_document
from trustdoc.preprocessing import iter_pdf_pages
from trustdoc.schemas.api import (
    DocumentDetailResponse,
    DocumentPageOCRResponse,
    DocumentPageSummary,
    DocumentStatus,
    DocumentSummary,
    QARequest,
    QAResponse,
)
from trustdoc.schemas.document import OCRDocumentResult
from trustdoc.services.inference import InferenceService

ALLOWED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff"}
ALLOWED_EXTENSIONS = ALLOWED_IMAGE_EXTENSIONS | {".pdf"}
CURATED_FUNSD_SAMPLES = (
    ("83823750", "83823750_Memo_Form.png"),
    ("82250337_0338", "82250337_Product_Spec_Form.png"),
    ("87137840", "87137840_Lab_Receipt_Form.png"),
    ("82253058_3059", "82253058_Financial_Request_Form.png"),
)


def _sanitize_filename(filename: str) -> str:
    base = Path(filename).name.strip() or "document"
    return re.sub(r"[^A-Za-z0-9._-]", "_", base)


class DocumentService:
    """Manages document persistence, PDF/image ingestion, OCR processing, and QA history."""

    def __init__(
        self,
        storage_dir: Path,
        session_factory: sessionmaker[Session],
        inference_service: InferenceService,
        funsd_test_images_dir: Path = Path("data/raw/funsd/dataset/testing_data/images"),
        funsd_test_ocr_cache: Path = Path("data/processed/funsd_ocr/test.json"),
    ):
        self.storage_dir = storage_dir
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.session_factory = session_factory
        self.inference_service = inference_service
        self.funsd_test_images_dir = funsd_test_images_dir
        self.funsd_test_ocr_cache = funsd_test_ocr_cache

    def seed_curated_funsd_samples(self) -> int:
        """Seed pre-cached held-out FUNSD sample forms when DB is empty for immediate exploration."""
        if not self.funsd_test_images_dir.is_dir() or not self.funsd_test_ocr_cache.is_file():
            return 0

        with self.session_factory() as session:
            existing = session.scalar(select(DocumentRecord.id).limit(1))
            if existing is not None:
                return 0

        ocr_raw = json.loads(self.funsd_test_ocr_cache.read_text(encoding="utf-8"))
        ocr_by_id = {item["document_id"]: OCRDocumentResult(**item) for item in ocr_raw}

        seeded = 0
        with self.session_factory() as session:
            for raw_id, display_name in CURATED_FUNSD_SAMPLES:
                src_img = self.funsd_test_images_dir / f"{raw_id}.png"
                ocr_doc = ocr_by_id.get(raw_id)
                if not src_img.is_file() or ocr_doc is None:
                    continue

                doc_id = f"sample-{raw_id}"
                doc_dir = self.storage_dir / "documents" / doc_id
                pages_dir = doc_dir / "pages"
                ocr_dir = doc_dir / "ocr"
                pages_dir.mkdir(parents=True, exist_ok=True)
                ocr_dir.mkdir(parents=True, exist_ok=True)

                dst_img = pages_dir / "page_1.png"
                shutil.copy2(src_img, dst_img)
                ocr_json = ocr_dir / "page_1.json"
                ocr_json.write_text(ocr_doc.model_dump_json(indent=2), encoding="utf-8")

                record = DocumentRecord(
                    id=doc_id,
                    filename=display_name,
                    source_type="funsd_sample",
                    content_type="image/png",
                    file_path=str(dst_img),
                    status="ready",
                    page_count=1,
                )
                page_record = DocumentPageRecord(
                    document_id=doc_id,
                    page_number=1,
                    image_path=str(dst_img),
                    ocr_json_path=str(ocr_json),
                    width=ocr_doc.width,
                    height=ocr_doc.height,
                    ocr_line_count=len(ocr_doc.lines),
                    mean_ocr_confidence=ocr_doc.quality.mean_ocr_confidence,
                    low_conf_ratio=ocr_doc.quality.low_conf_ratio,
                    laplacian_variance=ocr_doc.quality.laplacian_variance,
                    contrast_std=ocr_doc.quality.contrast_std,
                    ocr_runtime_seconds=ocr_doc.runtime_seconds,
                )
                session.add(record)
                session.add(page_record)
                seeded += 1

            session.commit()
        return seeded

    def ingest_upload(
        self,
        filename: str,
        content_type: str | None,
        data: bytes,
    ) -> DocumentSummary:
        """Validate uploaded bytes and create a pending document record."""
        if not data:
            raise ValueError("Uploaded file is empty")

        safe_name = _sanitize_filename(filename)
        ext = Path(safe_name).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file format '{ext or 'unknown'}'. "
                f"Supported formats: {sorted(ALLOWED_EXTENSIONS)}"
            )

        doc_id = f"doc-{uuid.uuid4().hex[:12]}"
        doc_dir = self.storage_dir / "documents" / doc_id
        raw_dir = doc_dir / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        raw_path = raw_dir / safe_name
        raw_path.write_bytes(data)

        source_type = "upload_pdf" if ext == ".pdf" else "upload_image"
        resolved_ct = content_type or ("application/pdf" if ext == ".pdf" else "image/png")

        with self.session_factory() as session:
            record = DocumentRecord(
                id=doc_id,
                filename=safe_name,
                source_type=source_type,
                content_type=resolved_ct,
                file_path=str(raw_path),
                status="pending",
                page_count=0,
            )
            session.add(record)
            session.commit()
            session.refresh(record)
            return self._to_summary(record)

    def recover_interrupted_documents(self) -> int:
        """Mark leftover pending/processing documents from prior server runs as failed."""
        with self.session_factory() as session:
            stuck = list(
                session.scalars(
                    select(DocumentRecord).where(
                        DocumentRecord.status.in_(("pending", "processing"))
                    )
                ).all()
            )
            for doc in stuck:
                doc.status = "failed"
                doc.error_message = (
                    "Document extraction was interrupted before completion. "
                    "Please delete this entry and upload the document again."
                )
                doc.updated_at = utc_now()
            if stuck:
                session.commit()
            return len(stuck)

    def _document_exists(self, doc_id: str) -> bool:
        with self.session_factory() as session:
            return session.get(DocumentRecord, doc_id) is not None

    def process_document(self, doc_id: str) -> None:
        """Render PDF/image pages and run text extraction + image quality profiling."""
        with self.session_factory() as session:
            record = session.get(DocumentRecord, doc_id)
            if record is None:
                return
            record.status = "processing"
            record.error_message = None
            record.updated_at = utc_now()
            session.commit()
            file_path = Path(record.file_path)
            source_type = record.source_type

        doc_dir = self.storage_dir / "documents" / doc_id
        pages_dir = doc_dir / "pages"
        ocr_dir = doc_dir / "ocr"
        pages_dir.mkdir(parents=True, exist_ok=True)
        ocr_dir.mkdir(parents=True, exist_ok=True)

        try:
            if source_type == "upload_pdf":
                page_stream = iter_pdf_pages(file_path, pages_dir, doc_id=doc_id)
            else:
                try:
                    with Image.open(file_path) as img:
                        rgb_img = img.convert("RGB")
                        page_1 = pages_dir / "page_1.png"
                        rgb_img.save(page_1, format="PNG")
                        page_stream = iter([(1, 1, page_1, None)])
                except UnidentifiedImageError as exc:
                    raise ValueError(f"Unreadable or corrupt image file: {exc}") from exc

            page_rows: list[DocumentPageRecord] = []
            for idx, _total_pages, page_path, preextracted_ocr in page_stream:
                if not self._document_exists(doc_id):
                    shutil.rmtree(doc_dir, ignore_errors=True)
                    return

                ocr_doc = (
                    preextracted_ocr
                    if preextracted_ocr is not None
                    else self.inference_service.extract_page_ocr(
                        page_path, document_id=f"{doc_id}_p{idx}"
                    )
                )
                if not self._document_exists(doc_id):
                    shutil.rmtree(doc_dir, ignore_errors=True)
                    return

                ocr_json = ocr_dir / f"page_{idx}.json"
                ocr_json.write_text(ocr_doc.model_dump_json(indent=2), encoding="utf-8")
                page_rows.append(
                    DocumentPageRecord(
                        document_id=doc_id,
                        page_number=idx,
                        image_path=str(page_path),
                        ocr_json_path=str(ocr_json),
                        width=ocr_doc.width,
                        height=ocr_doc.height,
                        ocr_line_count=len(ocr_doc.lines),
                        mean_ocr_confidence=ocr_doc.quality.mean_ocr_confidence,
                        low_conf_ratio=ocr_doc.quality.low_conf_ratio,
                        laplacian_variance=ocr_doc.quality.laplacian_variance,
                        contrast_std=ocr_doc.quality.contrast_std,
                        ocr_runtime_seconds=ocr_doc.runtime_seconds,
                    )
                )

            with self.session_factory() as session:
                db_doc = session.get(DocumentRecord, doc_id)
                if db_doc is None:
                    shutil.rmtree(doc_dir, ignore_errors=True)
                    return
                db_doc.pages.clear()
                session.flush()
                for page_row in page_rows:
                    session.add(page_row)
                db_doc.page_count = len(page_rows)
                db_doc.status = "ready"
                db_doc.error_message = None
                db_doc.updated_at = utc_now()
                session.commit()
        except Exception as exc:  # noqa: BLE001 - persist arbitrary worker failure state
            with self.session_factory() as session:
                db_doc = session.get(DocumentRecord, doc_id)
                if db_doc is not None:
                    db_doc.status = "failed"
                    db_doc.error_message = str(exc)
                    db_doc.updated_at = utc_now()
                    session.commit()

    def list_documents(self) -> list[DocumentSummary]:
        with self.session_factory() as session:
            records = list(
                session.scalars(
                    select(DocumentRecord).order_by(DocumentRecord.created_at.desc())
                ).all()
            )
            return [self._to_summary(rec) for rec in records]

    def get_document_detail(self, doc_id: str) -> DocumentDetailResponse:
        with self.session_factory() as session:
            record = session.get(DocumentRecord, doc_id)
            if record is None:
                raise LookupError(f"Document not found: {doc_id}")

            pages = [self._to_page_summary(doc_id, p) for p in record.pages]
            history = [
                QAResponse.model_validate_json(item.response_json) for item in record.qa_history
            ]
            return DocumentDetailResponse(
                document=self._to_summary(record),
                pages=pages,
                qa_history=history,
            )

    def delete_document(self, doc_id: str) -> None:
        with self.session_factory() as session:
            record = session.get(DocumentRecord, doc_id)
            if record is None:
                raise LookupError(f"Document not found: {doc_id}")
            session.delete(record)
            session.commit()

        doc_dir = self.storage_dir / "documents" / doc_id
        if doc_dir.is_dir():
            shutil.rmtree(doc_dir, ignore_errors=True)

    def get_page_ocr(self, doc_id: str, page_number: int) -> DocumentPageOCRResponse:
        with self.session_factory() as session:
            record = session.get(DocumentRecord, doc_id)
            if record is None:
                raise LookupError(f"Document not found: {doc_id}")
            if record.status != "ready":
                raise RuntimeError(
                    f"Document '{doc_id}' is not ready (status={record.status})"
                )
            page_rec = next((p for p in record.pages if p.page_number == page_number), None)
            if page_rec is None or page_rec.ocr_json_path is None:
                raise LookupError(f"Page {page_number} not found for document '{doc_id}'")

            ocr_doc = reconstruct_ocr_document(
                OCRDocumentResult.model_validate_json(
                    Path(page_rec.ocr_json_path).read_text(encoding="utf-8")
                )
            )
            kv_pairs = extract_key_value_pairs(ocr_doc)
            return DocumentPageOCRResponse(
                document_id=doc_id,
                page_number=page_number,
                width=ocr_doc.width,
                height=ocr_doc.height,
                lines=ocr_doc.lines,
                quality=ocr_doc.quality,
                image_url=f"/api/documents/{doc_id}/pages/{page_number}/image",
                key_value_pairs=kv_pairs,
            )

    def get_page_image_path(self, doc_id: str, page_number: int) -> Path:
        with self.session_factory() as session:
            record = session.get(DocumentRecord, doc_id)
            if record is None:
                raise LookupError(f"Document not found: {doc_id}")
            page_rec = next((p for p in record.pages if p.page_number == page_number), None)
            if page_rec is None:
                raise LookupError(f"Page {page_number} not found for document '{doc_id}'")
            img_path = Path(page_rec.image_path)
            if not img_path.is_file():
                raise LookupError(f"Rendered page image missing on disk: {img_path}")
            return img_path

    def clear_qa_history(self, doc_id: str) -> None:
        with self.session_factory() as session:
            record = session.get(DocumentRecord, doc_id)
            if record is None:
                raise LookupError(f"Document not found: {doc_id}")
            record.qa_history.clear()
            record.updated_at = utc_now()
            session.commit()

    def ask_question(self, doc_id: str, request: QARequest) -> QAResponse:
        with self.session_factory() as session:
            record = session.get(DocumentRecord, doc_id)
            if record is None:
                raise LookupError(f"Document not found: {doc_id}")
            if record.status != "ready":
                raise RuntimeError(
                    f"Document '{doc_id}' is not ready for QA (status={record.status})"
                )
            sorted_pages = sorted(record.pages, key=lambda p: p.page_number)
            chat_history = [
                (item.question, item.predicted_answer)
                for item in record.qa_history[-3:]
                if item.predicted_answer.strip()
            ]
            if request.page_number is not None:
                page_rec = next(
                    (p for p in sorted_pages if p.page_number == request.page_number), None
                )
                if page_rec is None or page_rec.ocr_json_path is None:
                    raise LookupError(
                        f"Page {request.page_number} not found for document '{doc_id}'"
                    )
                page_inputs = [
                    (
                        page_rec.page_number,
                        Path(page_rec.image_path),
                        Path(page_rec.ocr_json_path),
                    )
                ]
            else:
                page_inputs = [
                    (p.page_number, Path(p.image_path), Path(p.ocr_json_path))
                    for p in sorted_pages
                    if p.ocr_json_path is not None
                ]
                if not page_inputs:
                    raise LookupError(f"No extracted pages found for document '{doc_id}'")

        loaded_pages = [
            (
                pnum,
                OCRDocumentResult.model_validate_json(ocr_path.read_text(encoding="utf-8")),
                img_path,
            )
            for pnum, img_path, ocr_path in page_inputs
        ]
        target_page, pipeline_resp, eff_low, eff_high, conversational_reply = (
            self.inference_service.answer_document_question(
                pages=loaded_pages,
                question=request.question.strip(),
                tau_low=request.tau_low,
                tau_high=request.tau_high,
                chat_history=chat_history,
            )
        )

        query_id = f"qa-{uuid.uuid4().hex[:12]}"
        created_iso = utc_now().isoformat()
        rec = pipeline_resp.decision_record
        qa_response = QAResponse(
            query_id=query_id,
            document_id=doc_id,
            page_number=target_page,
            question=request.question.strip(),
            predicted_answer=rec.predicted_answer,
            conversational_reply=conversational_reply,
            raw_confidence=rec.raw_confidence,
            reliability_score=rec.reliability_score,
            decision=rec.decision,
            tau_low=eff_low,
            tau_high=eff_high,
            anchor_box=pipeline_resp.anchor_box,
            answer_box=pipeline_resp.answer_box,
            evidence_premise=pipeline_resp.evidence_premise,
            signals=rec.signals,
            reasons=rec.reasons,
            quality=pipeline_resp.quality,
            stage_latencies_ms=pipeline_resp.stage_latencies_ms,
            created_at=created_iso,
        )

        with self.session_factory() as session:
            session.add(
                QAHistoryRecord(
                    id=query_id,
                    document_id=doc_id,
                    page_number=target_page,
                    question=qa_response.question,
                    predicted_answer=qa_response.predicted_answer,
                    decision=qa_response.decision,
                    raw_confidence=qa_response.raw_confidence,
                    reliability_score=qa_response.reliability_score,
                    tau_low=qa_response.tau_low,
                    tau_high=qa_response.tau_high,
                    response_json=qa_response.model_dump_json(),
                )
            )
            session.commit()

        return qa_response

    def _to_page_summary(self, doc_id: str, page: DocumentPageRecord) -> DocumentPageSummary:
        return DocumentPageSummary(
            page_number=page.page_number,
            width=page.width,
            height=page.height,
            ocr_line_count=page.ocr_line_count,
            mean_ocr_confidence=page.mean_ocr_confidence,
            low_conf_ratio=page.low_conf_ratio,
            laplacian_variance=page.laplacian_variance,
            contrast_std=page.contrast_std,
            ocr_runtime_seconds=page.ocr_runtime_seconds,
            image_url=f"/api/documents/{doc_id}/pages/{page.page_number}/image",
        )

    def _to_summary(self, record: DocumentRecord) -> DocumentSummary:
        total_lines = sum(p.ocr_line_count for p in record.pages)
        mean_conf: float | None = None
        low_conf: float | None = None
        if record.pages:
            mean_conf = sum(p.mean_ocr_confidence for p in record.pages) / len(record.pages)
            low_conf = sum(p.low_conf_ratio for p in record.pages) / len(record.pages)

        return DocumentSummary(
            id=record.id,
            filename=record.filename,
            source_type=record.source_type,
            content_type=record.content_type,
            status=cast(DocumentStatus, record.status),
            error_message=record.error_message,
            page_count=record.page_count,
            created_at=record.created_at.isoformat(),
            updated_at=record.updated_at.isoformat(),
            mean_ocr_confidence=mean_conf,
            low_conf_ratio=low_conf,
            ocr_line_count=total_lines,
            query_count=len(record.qa_history),
        )
