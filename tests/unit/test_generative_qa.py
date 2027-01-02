from pathlib import Path

import numpy as np
import pandas as pd

from trustdoc.core import ALL_SIGNAL_COLUMNS, MultiSignalReliabilityEstimator
from trustdoc.ocr import RapidOCRExtractor
from trustdoc.pipeline import TrustDocPipeline
from trustdoc.qa import GroundedQwenGenerator
from trustdoc.schemas import (
    BoundingBox,
    DocumentQualityMetrics,
    OCRDocumentResult,
    OCRLine,
    QAPrediction,
)
from trustdoc.services import InferenceService
from trustdoc.verification import NLIVerifier


def test_grounded_qwen_generator_prompt_history_and_abstention():
    seen_prompts: list[str] = []

    def fake_generate(_sys: str, user_prompt: str, _max_tokens: int) -> str:
        seen_prompts.append(user_prompt)
        if "Steel tips" in user_prompt:
            return "INSUFFICIENT_EVIDENCE"
        return "The document specifies white tipping paper running at 150 m/min (Page 1)."

    gen = GroundedQwenGenerator(generate_callable=fake_generate)
    ans = gen.answer_from_context(
        question="Explain the change requested",
        evidence_excerpts=["[Page 1] Replace cork tip paper with white tipping paper at 150m/min."],
        chat_history=[("What is this about?", "A filter tip manufacturing change.")],
    )
    assert not ans.abstained
    assert "150 m/min" in ans.text
    assert "Prior User Questions" in seen_prompts[0]
    assert "What is this about?" in seen_prompts[0]
    assert "A filter tip manufacturing change." not in seen_prompts[0]

    miss = gen.answer_from_context(
        question="What is the Steel tips?",
        evidence_excerpts=["[Page 1] Filter tip memo."],
    )
    assert miss.abstained
    assert miss.text == ""


def test_inference_service_rescues_open_ended_query_and_respects_llm_abstention(tmp_path: Path):
    rows = []
    targets = []
    for i in range(50):
        pos = i % 2 == 0
        rows.append(
            {
                "raw_confidence": 0.95 if pos else 0.10,
                "score_margin_sigmoid": 0.90 if pos else 0.10,
                "has_answer": 1.0 if pos else 0.0,
                "question_token_coverage": 0.95 if pos else 0.05,
                "question_char_similarity": 0.90 if pos else 0.10,
                "answer_region_match": 0.95 if pos else 0.10,
                "qa_spatial_proximity": 0.85 if pos else 0.05,
                "same_row_or_column": 1.0 if pos else 0.0,
                "nli_entailment": 0.90 if pos else 0.05,
                "nli_contradiction": 0.04 if pos else 0.85,
                "nli_support_margin": 0.86 if pos else -0.80,
                "mean_ocr_confidence": 0.96,
                "low_conf_ratio": 0.01,
                "normalized_sharpness": 0.8,
            }
        )
        targets.append(1 if pos else 0)
    est = MultiSignalReliabilityEstimator(ALL_SIGNAL_COLUMNS, c=10.0).fit(
        pd.DataFrame(rows), np.asarray(targets)
    )

    ocr_doc = OCRDocumentResult(
        document_id="dense_memo",
        width=800,
        height=1000,
        lines=[
            OCRLine(
                text="Policy Update: Customers can cancel within 14 days for a full refund.",
                box=BoundingBox(x1=30, y1=40, x2=700, y2=80),
                confidence=0.97,
            ),
            OCRLine(
                text="Support contact: help@trustdoc.example",
                box=BoundingBox(x1=30, y1=100, x2=420, y2=135),
                confidence=0.96,
            ),
        ],
        quality=DocumentQualityMetrics(
            width=800,
            height=1000,
            laplacian_variance=4200.0,
            mean_intensity=240.0,
            contrast_std=45.0,
            foreground_ratio=0.1,
            ocr_line_count=2,
            mean_ocr_confidence=0.965,
            min_ocr_confidence=0.96,
            low_conf_ratio=0.0,
        ),
        runtime_seconds=0.1,
    )
    img_path = tmp_path / "dense.png"
    img_path.write_bytes(b"png")

    def empty_span_qa(ex, retrieved, _w, _h):
        return QAPrediction(
            example_id=ex.example_id,
            document_id=ex.document_id,
            question=ex.question,
            predicted_answer="",
            confidence=0.05,
            score_margin=-2.0,
            retrieved_regions=list(retrieved),
            latency_ms=1.0,
        )

    nli = NLIVerifier(
        score_callable=lambda pairs: [
            (0.91, 0.03) if "14 days" in h else (0.05, 0.85) for _, h in pairs
        ]
    )
    pipe = TrustDocPipeline(
        reliability_estimator=est,
        ocr_extractor=RapidOCRExtractor(ocr_callable=lambda _a: ([], [])),
        qa_model=object(),
        nli_verifier=nli,
    )
    gen = GroundedQwenGenerator(
        generate_callable=lambda _s, u, _m: (
            "Customers may cancel within 14 days to receive a full refund."
            if "refund policy" in u.lower()
            else "INSUFFICIENT_EVIDENCE"
        )
    )
    svc = InferenceService(
        pipeline=pipe,
        qa_callable=empty_span_qa,
        generator=gen,
        enable_generative_qa=True,
    )

    resp_ok, _, _, convo_ok = svc.answer_page_question(
        ocr_doc, img_path, "Explain the cancellation refund policy"
    )
    assert resp_ok.decision_record.decision in ("REVIEW", "ANSWER")
    assert "14 days" in convo_ok

    resp_miss, _, _, _ = svc.answer_page_question(
        ocr_doc, img_path, "What is the employee salary?"
    )
    assert resp_miss.decision_record.decision == "ABSTAIN"
