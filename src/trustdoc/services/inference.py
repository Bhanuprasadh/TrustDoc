from collections.abc import Callable
from pathlib import Path
from threading import RLock
from time import perf_counter
from typing import Any

from trustdoc.core import apply_selective_policy
from trustdoc.ocr import (
    RapidOCRExtractor,
    build_conversational_reply,
    extract_key_value_pairs,
    is_noise_header_line,
    is_summary_intent,
    reconstruct_ocr_document,
)
from trustdoc.pipeline import PipelineResponse, TrustDocPipeline
from trustdoc.schemas import (
    OCRDocumentResult,
    QAExample,
    QAPrediction,
    RetrievedRegion,
    TrustDecisionRecord,
    VerificationSignals,
)
from trustdoc.verification import NLIVerifier

DEFAULT_ESTIMATOR_PATH = Path("artifacts/models/trustdoc_reliability_rapidocr_v3.joblib")
V2_ESTIMATOR_PATH = Path("artifacts/models/trustdoc_reliability_rapidocr_v2.joblib")
FALLBACK_ESTIMATOR_PATH = Path("artifacts/models/trustdoc_reliability_rapidocr.joblib")
DEFAULT_LORA_NLI_DIR = Path("artifacts/models/lora_nli_verifier_multigenre")
FALLBACK_LORA_NLI_DIR = Path("artifacts/models/lora_nli_verifier")


class InferenceService:
    """Thread-safe service managing OCR extraction, token healing, and TrustDoc QA inference."""

    def __init__(
        self,
        estimator_path: Path | None = None,
        device: str = "cpu",
        ocr_extractor: RapidOCRExtractor | None = None,
        pipeline: TrustDocPipeline | None = None,
        qa_callable: Callable[[QAExample, list[RetrievedRegion], int, int], QAPrediction]
        | None = None,
        lora_nli_dir: Path | None = None,
    ):
        if estimator_path is not None:
            resolved_est = estimator_path
        elif DEFAULT_ESTIMATOR_PATH.is_file():
            resolved_est = DEFAULT_ESTIMATOR_PATH
        elif V2_ESTIMATOR_PATH.is_file():
            resolved_est = V2_ESTIMATOR_PATH
        else:
            resolved_est = FALLBACK_ESTIMATOR_PATH
        self.estimator_path = resolved_est
        self.device = device
        self._ocr_extractor = ocr_extractor
        self._pipeline = pipeline
        self._qa_callable = qa_callable
        if lora_nli_dir is not None:
            self.lora_nli_dir: Path | None = lora_nli_dir
        elif DEFAULT_LORA_NLI_DIR.is_dir():
            self.lora_nli_dir = DEFAULT_LORA_NLI_DIR
        else:
            self.lora_nli_dir = FALLBACK_LORA_NLI_DIR
        self._ocr_lock = RLock()
        self._pipeline_lock = RLock()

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
        with self._ocr_lock:
            if self._ocr_extractor is None:
                self._ocr_extractor = RapidOCRExtractor()
            return self._ocr_extractor

    def _get_pipeline(self) -> TrustDocPipeline:
        with self._pipeline_lock:
            if self._pipeline is None:
                if not self.estimator_path.is_file():
                    raise FileNotFoundError(
                        f"TrustDoc reliability estimator artifact missing at {self.estimator_path}"
                    )
                estimator, tau_low, tau_high = TrustDocPipeline.load_estimator(
                    self.estimator_path
                )
                extractor = self._get_ocr_extractor()
                use_lora_nli = (
                    self.lora_nli_dir is not None and self.lora_nli_dir.is_dir()
                )
                verifier = NLIVerifier(
                    checkpoint_path=self.lora_nli_dir if use_lora_nli else None,
                    device=self.device,
                )
                self._pipeline = TrustDocPipeline(
                    reliability_estimator=estimator,
                    ocr_extractor=extractor,
                    nli_verifier=verifier,
                    tau_low=tau_low,
                    tau_high=tau_high,
                    device=self.device,
                    structured_premise=use_lora_nli,
                )
            return self._pipeline

    def warmup(self) -> None:
        """Pre-load OCR engine, QA model, and NLI verifier cleanly in the background."""
        _ = self._get_ocr_extractor().engine
        if self.estimator_path.is_file():
            pipeline = self._get_pipeline()
            pipeline.nli_verifier._ensure_loaded()

    def extract_page_ocr(self, image_path: Path, document_id: str) -> OCRDocumentResult:
        extractor = self._get_ocr_extractor()
        raw_ocr = extractor.extract(image_path, document_id=document_id)
        return reconstruct_ocr_document(raw_ocr)

    def _synthesize_summary_response(
        self,
        reconstructed_ocr: OCRDocumentResult,
        tau_low: float,
        tau_high: float,
    ) -> tuple[PipelineResponse, str]:
        t0 = perf_counter()
        pairs = extract_key_value_pairs(reconstructed_ocr)
        clean_lines = [
            line.text
            for line in reconstructed_ocr.lines
            if line.text.strip() and not is_noise_header_line(line.text)
        ]
        if not clean_lines:
            clean_lines = [line.text for line in reconstructed_ocr.lines if line.text.strip()]
        top_lines = clean_lines[:5]
        mean_conf = float(reconstructed_ocr.quality.mean_ocr_confidence)
        sharp_norm = float(min(1.0, reconstructed_ocr.quality.laplacian_variance / 5000.0))

        excerpt = " | ".join(top_lines)
        if pairs:
            formatted_fields = "; ".join(f"{p['key']}: {p['value']}" for p in pairs[:6])
            bullet_fields = "\n".join(f"- {p['key']}: {p['value']}" for p in pairs[:10])
            heading = " — ".join(top_lines[:3])
            summary_answer = formatted_fields
            anchor_box = pairs[0]["anchor_box"]
            answer_box = pairs[0]["answer_box"]
            convo = (
                f"**Document Overview** ({len(reconstructed_ocr.lines)} text regions · "
                f"{mean_conf * 100:.1f}% text confidence)\n"
                f"{heading}\n\n"
                f"**Extracted Key Fields**\n"
                f"{bullet_fields}"
            )
        else:
            summary_answer = excerpt or "No readable text detected on this page."
            bullet_lines = "\n".join(f"- {line}" for line in top_lines)
            anchor_box = reconstructed_ocr.lines[0].box if reconstructed_ocr.lines else None
            answer_box = anchor_box
            convo = (
                f"**Document Overview** ({len(reconstructed_ocr.lines)} text regions · "
                f"{mean_conf * 100:.1f}% text confidence)\n\n"
                f"**Opening Content**\n"
                f"{bullet_lines or summary_answer}"
            )

        reliability = float(min(0.95, max(0.25, 0.55 * mean_conf + 0.35 * (1.0 - reconstructed_ocr.quality.low_conf_ratio))))
        decision = apply_selective_policy(
            reliability,
            has_answer=bool(reconstructed_ocr.lines),
            tau_low=tau_low,
            tau_high=tau_high,
        )
        reasons: list[str] = []
        if reconstructed_ocr.quality.low_conf_ratio > 0.15:
            reasons.append("degraded_ocr_quality")
        if sharp_norm < 0.2:
            reasons.append("low_image_sharpness")

        signals = VerificationSignals(
            raw_confidence=mean_conf,
            score_margin_sigmoid=mean_conf,
            has_answer=1.0 if reconstructed_ocr.lines else 0.0,
            question_token_coverage=1.0 if pairs else 0.5,
            question_char_similarity=1.0 if pairs else 0.5,
            answer_region_match=1.0 if reconstructed_ocr.lines else 0.0,
            qa_spatial_proximity=1.0 if pairs else 0.5,
            same_row_or_column=1.0 if pairs else 0.0,
            nli_entailment=mean_conf,
            nli_contradiction=max(0.0, 1.0 - mean_conf) * 0.2,
            nli_support_margin=max(0.0, 2.0 * mean_conf - 1.0),
            mean_ocr_confidence=mean_conf,
            low_conf_ratio=float(reconstructed_ocr.quality.low_conf_ratio),
            normalized_sharpness=sharp_norm,
        )

        elapsed_ms = (perf_counter() - t0) * 1000.0
        record = TrustDecisionRecord(
            example_id=f"{reconstructed_ocr.document_id}_summary",
            document_id=reconstructed_ocr.document_id,
            predicted_answer=summary_answer if decision != "ABSTAIN" else "",
            raw_confidence=mean_conf,
            reliability_score=reliability,
            decision=decision,
            signals=signals,
            reasons=reasons,
        )
        resp = PipelineResponse(
            decision_record=record,
            quality=reconstructed_ocr.quality,
            anchor_box=anchor_box,
            answer_box=answer_box,
            evidence_premise=excerpt,
            stage_latencies_ms={"total_ms": elapsed_ms},
        )
        return resp, convo

    def answer_page_question(
        self,
        ocr_doc: OCRDocumentResult,
        image_path: Path,
        question: str,
        tau_low: float | None = None,
        tau_high: float | None = None,
    ) -> tuple[PipelineResponse, float, float, str]:
        pipeline = self._get_pipeline()
        effective_low = pipeline.tau_low if tau_low is None else tau_low
        effective_high = pipeline.tau_high if tau_high is None else tau_high
        if effective_low >= effective_high:
            raise ValueError(
                f"Abstention threshold ({effective_low}) must be less than Auto-Answer threshold ({effective_high})"
            )

        reconstructed_ocr = reconstruct_ocr_document(ocr_doc)

        if is_summary_intent(question):
            summary_resp, convo = self._synthesize_summary_response(
                reconstructed_ocr, effective_low, effective_high
            )
            return summary_resp, effective_low, effective_high, convo

        response: Any = pipeline.run_on_image(
            image_path=image_path,
            question=question,
            document_id=reconstructed_ocr.document_id,
            cached_ocr=reconstructed_ocr,
            qa_callable=self._qa_callable,
            tau_low=effective_low,
            tau_high=effective_high,
        )
        rec = response.decision_record
        convo = build_conversational_reply(
            question=question,
            predicted_answer=rec.predicted_answer,
            decision=rec.decision,
            reliability_score=rec.reliability_score,
            raw_confidence=rec.raw_confidence,
            evidence_premise=response.evidence_premise,
            reasons=rec.reasons,
            ocr_line_count=len(reconstructed_ocr.lines),
        )
        return response, effective_low, effective_high, convo
