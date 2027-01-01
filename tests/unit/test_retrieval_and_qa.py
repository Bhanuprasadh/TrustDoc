from pathlib import Path

import pytest
import torch
from PIL import Image
from transformers import AutoTokenizer

from trustdoc.datasets.funsd import FUNSDDocument
from trustdoc.qa import (
    anls_score,
    build_funsd_qa_examples,
    evaluate_qa_predictions,
    evaluate_retrieval,
    exact_match_score,
    token_f1_score,
)
from trustdoc.qa.models import _extract_best_span
from trustdoc.retrieval import (
    BM25Retriever,
    TFIDFRetriever,
    build_ocr_regions,
    build_oracle_regions,
    expand_with_spatial_neighbors,
    format_evidence_context,
)
from trustdoc.schemas import (
    BoundingBox,
    DocumentQualityMetrics,
    OCRDocumentResult,
    OCRLine,
    QAPrediction,
)


def _sample_funsd_doc(tmp_path: Path, doc_id: str, q_text: str, a_text: str) -> FUNSDDocument:
    img_path = tmp_path / f"{doc_id}.png"
    Image.new("RGB", (300, 300), color="white").save(img_path)
    return FUNSDDocument(
        document_id=doc_id,
        split="train",
        image_path=img_path,
        annotation_path=Path(f"{doc_id}.json"),
        width=300,
        height=300,
        entities=[
            {
                "id": 0,
                "text": q_text,
                "box": [20, 40, 120, 60],
                "label": "question",
                "words": [],
                "linking": [[0, 1]],
            },
            {
                "id": 1,
                "text": a_text,
                "box": [140, 40, 240, 60],
                "label": "answer",
                "words": [],
                "linking": [[0, 1]],
            },
            {
                "id": 2,
                "text": "Unrelated Footer",
                "box": [20, 250, 180, 270],
                "label": "other",
                "words": [],
                "linking": [],
            },
        ],
    )


def test_regions_retrievers_and_spatial_expansion(tmp_path):
    doc = _sample_funsd_doc(tmp_path, "d1", "Invoice Date:", "12/05/2025")
    regions = build_oracle_regions(doc)
    assert len(regions) == 3

    bm25 = BM25Retriever(regions)
    tfidf = TFIDFRetriever(regions)
    r_bm25 = bm25.retrieve("What is the Invoice Date?", top_k=1)
    r_tfidf = tfidf.retrieve("Invoice Date", top_k=1)
    assert r_bm25[0].region.text == "Invoice Date:"
    assert r_tfidf[0].region.text == "Invoice Date:"

    expanded = expand_with_spatial_neighbors(r_bm25, regions, max_total=2, neighbors_per_seed=1)
    assert len(expanded) == 2
    assert any(item.region.text == "12/05/2025" for item in expanded)
    ctx = format_evidence_context(expanded)
    assert "Invoice Date:" in ctx and "12/05/2025" in ctx

    ocr_doc = OCRDocumentResult(
        document_id="d1",
        width=300,
        height=300,
        lines=[OCRLine(text="Invoice Date:", box=BoundingBox(x1=20, y1=40, x2=120, y2=60), confidence=0.95)],
        quality=DocumentQualityMetrics(
            width=300,
            height=300,
            laplacian_variance=100.0,
            mean_intensity=240.0,
            contrast_std=20.0,
            foreground_ratio=0.05,
            ocr_line_count=1,
            mean_ocr_confidence=0.95,
            min_ocr_confidence=0.95,
            low_conf_ratio=0.0,
        ),
        runtime_seconds=0.1,
    )
    ocr_regions = build_ocr_regions(ocr_doc)
    assert len(ocr_regions) == 1
    assert ocr_regions[0].ocr_confidence == pytest.approx(0.95)


def test_funsd_qa_builder_and_metrics(tmp_path):
    doc1 = _sample_funsd_doc(tmp_path, "d1", "Invoice Date:", "12/05/2025")
    doc2 = _sample_funsd_doc(tmp_path, "d2", "Author Name:", "Jane Doe")

    examples = build_funsd_qa_examples([doc1, doc2], unanswerable_ratio=0.33, seed=42)
    ans = [e for e in examples if e.is_answerable]
    unans = [e for e in examples if not e.is_answerable]
    assert len(ans) == 2
    assert len(unans) == 1
    assert unans[0].answers == []

    assert exact_match_score("12/05/2025", ["12/05/2025"]) == 1.0
    assert token_f1_score("Jane Doe", ["Jane Smith"]) == pytest.approx(0.5)
    assert anls_score("Jane Doe", ["Jane Doe"]) == pytest.approx(1.0)
    assert anls_score("completely wrong", ["Jane Doe"]) == 0.0

    # Retrieval evaluation check
    regions_map = {
        "d1": build_oracle_regions(doc1),
        "d2": build_oracle_regions(doc2),
    }
    retrieved = {}
    for ex in ans:
        r0 = BM25Retriever(regions_map[ex.document_id]).retrieve(ex.question, top_k=1)
        retrieved[ex.example_id] = expand_with_spatial_neighbors(r0, regions_map[ex.document_id], max_total=3)
    ret_metrics = evaluate_retrieval(ans, retrieved, k_values=(1, 3))
    assert ret_metrics["recall@3"] == pytest.approx(1.0)

    preds = [
        QAPrediction(
            example_id=ans[0].example_id,
            document_id=ans[0].document_id,
            question=ans[0].question,
            predicted_answer=ans[0].answers[0],
            confidence=0.9,
            latency_ms=1.0,
        ),
        QAPrediction(
            example_id=ans[1].example_id,
            document_id=ans[1].document_id,
            question=ans[1].question,
            predicted_answer="wrong",
            confidence=0.3,
            latency_ms=1.0,
        ),
        QAPrediction(
            example_id=unans[0].example_id,
            document_id=unans[0].document_id,
            question=unans[0].question,
            predicted_answer="hallucinated",
            confidence=0.4,
            latency_ms=1.0,
        ),
    ]
    raw = evaluate_qa_predictions(examples, preds, confidence_threshold=None)
    filtered = evaluate_qa_predictions(examples, preds, confidence_threshold=0.5)
    assert raw["answerable_em"] == pytest.approx(0.5)
    assert raw["unsupported_answer_rate"] == pytest.approx(1.0)
    assert filtered["unsupported_answer_rate"] == pytest.approx(0.0)


def test_extract_best_span_null_and_valid():
    tok = AutoTokenizer.from_pretrained("distilbert-base-uncased", local_files_only=True)
    enc = tok("What is date?", "Invoice date is May 5", return_tensors="pt")
    seq_ids = enc.sequence_ids(0)
    ctx_start = next(i for i, sid in enumerate(seq_ids) if sid == 1)
    n = enc["input_ids"].shape[1]

    start_logits = torch.full((n,), -5.0)
    end_logits = torch.full((n,), -5.0)
    # High score at CLS -> null answer
    start_logits[0] = 5.0
    end_logits[0] = 5.0
    ans_null, conf_null, _ = _extract_best_span(start_logits, end_logits, enc["input_ids"][0], tok, ctx_start)
    assert ans_null == ""
    assert conf_null == 0.0

    # High score inside context -> non-empty span
    start_logits[ctx_start] = 8.0
    end_logits[ctx_start + 1] = 8.0
    ans, conf, margin = _extract_best_span(start_logits, end_logits, enc["input_ids"][0], tok, ctx_start)
    assert ans != ""
    assert conf > 0.5
    assert margin > 0.0
