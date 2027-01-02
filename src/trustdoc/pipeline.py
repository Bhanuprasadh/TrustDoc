from collections.abc import Callable
from pathlib import Path
from time import perf_counter
from typing import Any

import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from pydantic import BaseModel, ConfigDict, Field

from trustdoc.core import (
    MultiSignalReliabilityEstimator,
    apply_selective_policy,
    explain_signals,
)
from trustdoc.ocr import RapidOCRExtractor
from trustdoc.qa import LayoutLMDocQABaseline, clean_question_label
from trustdoc.retrieval import build_ocr_regions
from trustdoc.schemas import (
    BoundingBox,
    DecisionOutcome,
    DocumentQualityMetrics,
    DocumentRegion,
    OCRDocumentResult,
    QAExample,
    QAPrediction,
    RetrievedRegion,
    TrustDecisionRecord,
    VerificationSignals,
)
from trustdoc.verification import (
    NLIVerifier,
    build_structured_verification_premise,
    build_verification_hypothesis,
    build_verification_premise,
    compute_answer_grounding_signals,
    compute_question_grounding_signals,
)


class PipelineResponse(BaseModel):
    """Complete end-to-end TrustDoc document QA output with timing and grounding boxes."""

    model_config = ConfigDict(extra="forbid")

    decision_record: TrustDecisionRecord
    quality: DocumentQualityMetrics
    anchor_box: BoundingBox | None = None
    answer_box: BoundingBox | None = None
    evidence_premise: str = ""
    stage_latencies_ms: dict[str, float] = Field(default_factory=dict)


class TrustDocPipeline:
    """End-to-end Trustworthy Document Understanding & Selective QA pipeline."""

    def __init__(
        self,
        reliability_estimator: MultiSignalReliabilityEstimator,
        ocr_extractor: RapidOCRExtractor | None = None,
        qa_model: Any | None = None,
        nli_verifier: NLIVerifier | None = None,
        tau_low: float = 0.35,
        tau_high: float = 0.65,
        device: str = "cpu",
        structured_premise: bool = False,
    ):
        self.reliability_estimator = reliability_estimator
        self.ocr_extractor = ocr_extractor or RapidOCRExtractor()
        self.qa_model = qa_model or LayoutLMDocQABaseline(device=device)
        self.nli_verifier = nli_verifier or NLIVerifier(device=device)
        self.tau_low = tau_low
        self.tau_high = tau_high
        self.structured_premise = structured_premise

    def save_estimator(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "estimator": self.reliability_estimator,
                "tau_low": self.tau_low,
                "tau_high": self.tau_high,
            },
            path,
        )

    @classmethod
    def load_estimator(cls, path: Path) -> tuple[MultiSignalReliabilityEstimator, float, float]:
        payload = joblib.load(path)
        tau_low = float(payload.get("tau_low", 0.35))
        tau_high = float(payload.get("tau_high", 0.65))
        if tau_high <= tau_low:
            tau_high = max(0.65, round(tau_low + 0.30, 2))
        return payload["estimator"], tau_low, tau_high

    def run_on_image(
        self,
        image_path: Path | str,
        question: str,
        document_id: str | None = None,
        cached_ocr: OCRDocumentResult | None = None,
        qa_callable: Callable[[QAExample, list[RetrievedRegion], int, int], QAPrediction] | None = None,
        tau_low: float | None = None,
        tau_high: float | None = None,
    ) -> PipelineResponse:
        """Run OCR, QA, grounding verification, NLI, and selective decision policy."""
        latencies: dict[str, float] = {}
        doc_id = document_id or Path(image_path).stem

        t0 = perf_counter()
        ocr_doc = cached_ocr if cached_ocr is not None else self.ocr_extractor.extract(image_path, doc_id)
        latencies["ocr_and_quality_ms"] = (perf_counter() - t0) * 1000.0

        regions = build_ocr_regions(ocr_doc)
        return self.run_on_regions(
            document_id=doc_id,
            question=question,
            regions=regions,
            quality=ocr_doc.quality,
            image_width=ocr_doc.width,
            image_height=ocr_doc.height,
            prior_latencies=latencies,
            qa_callable=qa_callable,
            tau_low=tau_low,
            tau_high=tau_high,
        )

    def run_on_regions(
        self,
        document_id: str,
        question: str,
        regions: list[DocumentRegion],
        quality: DocumentQualityMetrics,
        image_width: int,
        image_height: int,
        prior_latencies: dict[str, float] | None = None,
        qa_callable: Callable[[QAExample, list[RetrievedRegion], int, int], QAPrediction] | None = None,
        tau_low: float | None = None,
        tau_high: float | None = None,
    ) -> PipelineResponse:
        """Execute QA, evidence grounding, NLI verification, and 3-way selective policy."""
        latencies = dict(prior_latencies or {})
        example = QAExample(
            example_id=f"{document_id}_query",
            document_id=document_id,
            question=question,
            question_text_raw=clean_question_label(question.removeprefix("What is the ").rstrip("?")),
            answers=[],
            is_answerable=True,
        )

        ranked_regions = [
            RetrievedRegion(region=r, score=1.0, rank=idx)
            for idx, r in enumerate(regions, start=1)
        ]

        t1 = perf_counter()
        if qa_callable is not None:
            qa_pred = qa_callable(example, ranked_regions, image_width, image_height)
        else:
            qa_pred = self.qa_model.predict(example, ranked_regions, image_width, image_height)
        latencies["qa_inference_ms"] = (perf_counter() - t1) * 1000.0

        t2 = perf_counter()
        q_tok_cov, q_char_sim, anchor_reg = compute_question_grounding_signals(
            example.question_text_raw, regions
        )
        ans_match, prox, aligned, ans_reg = compute_answer_grounding_signals(
            qa_pred.predicted_answer, anchor_reg, regions
        )

        has_ans = 1.0 if qa_pred.predicted_answer.strip() else 0.0
        premise = ""
        entail, contra = 0.0, 0.0
        if has_ans > 0.5:
            premise = (
                build_structured_verification_premise(anchor_reg, ans_reg, regions)
                if self.structured_premise
                else build_verification_premise(anchor_reg, ans_reg, regions)
            )
            hypothesis = build_verification_hypothesis(question, qa_pred.predicted_answer)
            entail, contra = self.nli_verifier.score_pairs([(premise, hypothesis)])[0]
        latencies["verification_and_nli_ms"] = (perf_counter() - t2) * 1000.0

        t3 = perf_counter()
        margin_sig = (
            float(1.0 / (1.0 + np.exp(-qa_pred.score_margin)))
            if qa_pred.score_margin is not None
            else qa_pred.confidence
        )
        signals = VerificationSignals(
            raw_confidence=float(qa_pred.confidence),
            score_margin_sigmoid=margin_sig,
            has_answer=has_ans,
            question_token_coverage=q_tok_cov,
            question_char_similarity=q_char_sim,
            answer_region_match=ans_match,
            qa_spatial_proximity=prox,
            same_row_or_column=aligned,
            nli_entailment=entail,
            nli_contradiction=contra,
            nli_support_margin=entail - contra if has_ans > 0.5 else -1.0,
            mean_ocr_confidence=float(quality.mean_ocr_confidence),
            low_conf_ratio=float(quality.low_conf_ratio),
            normalized_sharpness=float(min(1.0, quality.laplacian_variance / 5000.0)),
        )

        sig_df = pd.DataFrame([signals.model_dump()])
        reliability_score = float(self.reliability_estimator.predict_proba(sig_df)[0])
        effective_low = self.tau_low if tau_low is None else tau_low
        effective_high = self.tau_high if tau_high is None else tau_high
        decision: DecisionOutcome = apply_selective_policy(
            reliability_score,
            has_answer=bool(has_ans > 0.5),
            tau_low=effective_low,
            tau_high=effective_high,
        )
        reasons = explain_signals(signals)
        latencies["reliability_policy_ms"] = (perf_counter() - t3) * 1000.0
        latencies["total_ms"] = sum(latencies.values())

        record = TrustDecisionRecord(
            example_id=example.example_id,
            document_id=document_id,
            predicted_answer=qa_pred.predicted_answer if decision != "ABSTAIN" else "",
            raw_confidence=qa_pred.confidence,
            reliability_score=reliability_score,
            decision=decision,
            signals=signals,
            reasons=reasons,
        )
        return PipelineResponse(
            decision_record=record,
            quality=quality,
            anchor_box=anchor_reg.box if anchor_reg is not None else None,
            answer_box=ans_reg.box if ans_reg is not None else None,
            evidence_premise=premise,
            stage_latencies_ms=latencies,
        )


def render_evidence_overlay(
    image_path: Path | str,
    response: PipelineResponse,
    output_path: Path,
) -> Path:
    """Render document image highlighting question anchor, answer evidence, and decision."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(image_path) as img:
        canvas = img.convert("RGB")

    draw = ImageDraw.Draw(canvas)
    if response.anchor_box is not None:
        draw.rectangle(response.anchor_box.to_list(), outline=(30, 120, 220), width=3)
    if response.answer_box is not None:
        color = (20, 160, 70) if response.decision_record.decision == "ANSWER" else (220, 140, 20)
        draw.rectangle(response.answer_box.to_list(), outline=color, width=3)

    canvas.save(output_path)
    return output_path
