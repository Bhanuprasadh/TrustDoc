from collections.abc import Callable
from pathlib import Path
from threading import Lock
from typing import Any

from trustdoc.ocr import RapidOCRExtractor
from trustdoc.pipeline import PipelineResponse, TrustDocPipeline
from trustdoc.schemas import (
    OCRDocumentResult,
    QAExample,
    QAPrediction,
    RetrievedRegion,
)

DEFAULT_ESTIMATOR_PATH = Path("artifacts/models/trustdoc_reliability_rapidocr.joblib")


class InferenceService:
    """Thread-safe service managing OCR extraction and TrustDoc QA model inference."""

    def __init__(
        self,
        estimator_path: Path = DEFAULT_ESTIMATOR_PATH,
        device: str = "cpu",
        ocr_extractor: RapidOCRExtractor | None = None,
        pipeline: TrustDocPipeline | None = None,
        qa_callable: Callable[[QAExample, list[RetrievedRegion], int, int], QAPrediction]
        | None = None,
    ):
        self.estimator_path = estimator_path
        self.device = device
        self._ocr_extractor = ocr_extractor
        self._pipeline = pipeline
        self._qa_callable = qa_callable
        self._lock = Lock()

    def is_estimator_ready(self) -> bool:
        return self._pipeline is not None or self.estimator_path.is_file()

    def get_default_thresholds(self) -> tuple[float, float]:
        if self._pipeline is not None:
            return self._pipeline.tau_low, self._pipeline.tau_high
        if self.estimator_path.is_file():
            _, tau_low, tau_high = TrustDocPipeline.load_estimator(self.estimator_path)
            return tau_low, tau_high
        return 0.35, 0.65

    def _get_ocr_extractor(self) -> RapidOCRExtractor:
        with self._lock:
            if self._ocr_extractor is None:
                self._ocr_extractor = RapidOCRExtractor()
            return self._ocr_extractor

    def _get_pipeline(self) -> TrustDocPipeline:
        with self._lock:
            if self._pipeline is None:
                if not self.estimator_path.is_file():
                    raise FileNotFoundError(
                        f"TrustDoc reliability estimator artifact missing at {self.estimator_path}"
                    )
                estimator, tau_low, tau_high = TrustDocPipeline.load_estimator(
                    self.estimator_path
                )
                self._pipeline = TrustDocPipeline(
                    reliability_estimator=estimator,
                    ocr_extractor=self._get_ocr_extractor(),
                    tau_low=tau_low,
                    tau_high=tau_high,
                    device=self.device,
                )
            return self._pipeline

    def extract_page_ocr(self, image_path: Path, document_id: str) -> OCRDocumentResult:
        extractor = self._get_ocr_extractor()
        return extractor.extract(image_path, document_id=document_id)

    def answer_page_question(
        self,
        ocr_doc: OCRDocumentResult,
        image_path: Path,
        question: str,
        tau_low: float | None = None,
        tau_high: float | None = None,
    ) -> tuple[PipelineResponse, float, float]:
        pipeline = self._get_pipeline()
        effective_low = pipeline.tau_low if tau_low is None else tau_low
        effective_high = pipeline.tau_high if tau_high is None else tau_high
        if effective_low >= effective_high:
            raise ValueError(
                f"tau_low ({effective_low}) must be strictly less than tau_high ({effective_high})"
            )

        response: Any = pipeline.run_on_image(
            image_path=image_path,
            question=question,
            document_id=ocr_doc.document_id,
            cached_ocr=ocr_doc,
            qa_callable=self._qa_callable,
            tau_low=effective_low,
            tau_high=effective_high,
        )
        return response, effective_low, effective_high
