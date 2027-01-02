from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from trustdoc.api import create_app
from trustdoc.core import ALL_SIGNAL_COLUMNS, MultiSignalReliabilityEstimator
from trustdoc.ocr import RapidOCRExtractor
from trustdoc.pipeline import TrustDocPipeline
from trustdoc.schemas import QAPrediction
from trustdoc.services import InferenceService
from trustdoc.verification import NLIVerifier


def _make_fake_inference_service() -> InferenceService:
    rng = np.random.default_rng(7)
    rows = []
    targets = []
    for i in range(60):
        pos = i % 3 == 0
        high_conf_hallucination = i % 3 == 1
        noise = float(rng.normal(0.0, 0.05))
        rows.append(
            {
                "raw_confidence": float(np.clip((0.95 if (pos or high_conf_hallucination) else 0.15) + noise, 0.01, 0.99)),
                "score_margin_sigmoid": float(np.clip((0.90 if (pos or high_conf_hallucination) else 0.10) + noise, 0.01, 0.99)),
                "has_answer": 1.0 if (pos or high_conf_hallucination) else 0.0,
                "question_token_coverage": float(np.clip((0.95 if pos else 0.05) + noise, 0.0, 1.0)),
                "question_char_similarity": float(np.clip((0.90 if pos else 0.15) + noise, 0.0, 1.0)),
                "answer_region_match": float(np.clip((0.95 if pos else 0.15) + noise, 0.0, 1.0)),
                "qa_spatial_proximity": float(np.clip((0.85 if pos else 0.05) + noise, 0.0, 1.0)),
                "same_row_or_column": 1.0 if pos else 0.0,
                "nli_entailment": float(np.clip((0.88 if pos else 0.05) + noise, 0.0, 1.0)),
                "nli_contradiction": float(np.clip((0.04 if pos else 0.80) + noise, 0.0, 1.0)),
                "nli_support_margin": float(np.clip((0.84 if pos else -0.75) + noise, -1.0, 1.0)),
                "mean_ocr_confidence": float(np.clip(0.95 + 0.02 * noise, 0.5, 1.0)),
                "low_conf_ratio": float(np.clip(0.02 + abs(noise), 0.0, 1.0)),
                "normalized_sharpness": float(rng.uniform(0.05, 0.95)),
            }
        )
        targets.append(1 if pos else 0)

    estimator = MultiSignalReliabilityEstimator(ALL_SIGNAL_COLUMNS, c=10.0).fit(
        pd.DataFrame(rows), np.asarray(targets)
    )

    def mock_ocr_callable(_img_array):
        return (
            [
                ([[20, 40], [180, 40], [180, 70], [20, 70]], "Invoice Date:", 0.96),
                ([[200, 40], [340, 40], [340, 70], [200, 70]], "2027-01-01", 0.97),
            ],
            [0.01],
        )

    ocr_extractor = RapidOCRExtractor(ocr_callable=mock_ocr_callable)
    nli_verifier = NLIVerifier(
        score_callable=lambda pairs: [
            (0.92, 0.03) if "Invoice Date" in hyp else (0.05, 0.80) for _, hyp in pairs
        ]
    )
    pipeline = TrustDocPipeline(
        reliability_estimator=estimator,
        ocr_extractor=ocr_extractor,
        qa_model=object(),
        nli_verifier=nli_verifier,
    )

    def mock_qa(ex, retrieved, _w, _h):
        if "Invoice Date" in ex.question:
            return QAPrediction(
                example_id=ex.example_id,
                document_id=ex.document_id,
                question=ex.question,
                predicted_answer="2027-01-01",
                confidence=0.96,
                score_margin=3.1,
                retrieved_regions=retrieved,
                latency_ms=4.0,
            )
        return QAPrediction(
            example_id=ex.example_id,
            document_id=ex.document_id,
            question=ex.question,
            predicted_answer="HALLUCINATION",
            confidence=0.95,
            score_margin=2.5,
            retrieved_regions=retrieved,
            latency_ms=4.0,
        )

    return InferenceService(
        estimator_path=Path("artifacts/models/trustdoc_reliability_rapidocr.joblib"),
        ocr_extractor=ocr_extractor,
        pipeline=pipeline,
        qa_callable=mock_qa,
    )


def _create_sample_png_bytes() -> bytes:
    img = Image.new("RGB", (400, 200), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.text((20, 40), "Invoice Date: 2027-01-01", fill=(0, 0, 0))
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _create_sample_pdf_bytes() -> bytes:
    p1 = Image.new("RGB", (400, 200), (255, 255, 255))
    p2 = Image.new("RGB", (400, 200), (245, 245, 245))
    buf = BytesIO()
    p1.save(buf, format="PDF", save_all=True, append_images=[p2])
    return buf.getvalue()


def test_api_upload_pdf_image_qa_and_experiments(tmp_path: Path):
    app = create_app(
        storage_dir=tmp_path / "storage",
        inference_service=_make_fake_inference_service(),
        experiments_root=Path("artifacts/experiments"),
        seed_samples=False,
    )
    client = TestClient(app)

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.json()["database_backend"] == "sqlite"

    # Reject unsupported format cleanly
    bad_up = client.post(
        "/api/documents/upload",
        files={"file": ("malware.exe", b"xyz", "application/octet-stream")},
    )
    assert bad_up.status_code == 400

    # Upload a 2-page PDF and verify page rendering & OCR lines
    pdf_resp = client.post(
        "/api/documents/upload",
        files={"file": ("invoice_packet.pdf", _create_sample_pdf_bytes(), "application/pdf")},
    )
    assert pdf_resp.status_code == 202
    pdf_doc_id = pdf_resp.json()["id"]

    pdf_detail = client.get(f"/api/documents/{pdf_doc_id}")
    assert pdf_detail.status_code == 200
    assert pdf_detail.json()["document"]["status"] == "ready"
    assert pdf_detail.json()["document"]["page_count"] == 2

    page_2_ocr = client.get(f"/api/documents/{pdf_doc_id}/pages/2")
    assert page_2_ocr.status_code == 200
    assert len(page_2_ocr.json()["lines"]) == 2

    img_resp = client.get(f"/api/documents/{pdf_doc_id}/pages/1/image")
    assert img_resp.status_code == 200
    assert img_resp.headers["content-type"] == "image/png"

    # Upload PNG and ask answerable + unanswerable questions
    png_resp = client.post(
        "/api/documents/upload",
        files={"file": ("scan.png", _create_sample_png_bytes(), "image/png")},
    )
    assert png_resp.status_code == 202
    png_doc_id = png_resp.json()["id"]

    qa_ok = client.post(
        f"/api/documents/{png_doc_id}/qa",
        json={"question": "What is the Invoice Date?", "page_number": 1},
    )
    assert qa_ok.status_code == 200
    assert qa_ok.json()["decision"] == "ANSWER"
    assert qa_ok.json()["predicted_answer"] == "2027-01-01"
    assert qa_ok.json()["anchor_box"] is not None
    assert qa_ok.json()["answer_box"] is not None

    qa_abstain = client.post(
        f"/api/documents/{png_doc_id}/qa",
        json={"question": "What is the Steel Tips?", "page_number": 1},
    )
    assert qa_abstain.status_code == 200
    assert qa_abstain.json()["decision"] == "ABSTAIN"
    assert qa_abstain.json()["predicted_answer"] == ""
    assert "abstain" in qa_abstain.json()["conversational_reply"].lower()

    # Summary intent should return conversational field overview
    qa_summary = client.post(
        f"/api/documents/{png_doc_id}/qa",
        json={"question": "Summarize this document", "page_number": 1},
    )
    assert qa_summary.status_code == 200
    assert "Invoice Date: 2027-01-01" in qa_summary.json()["conversational_reply"]

    # Experiments endpoint returns real held-out test results when artifacts exist
    exp_resp = client.get("/api/experiments/overview")
    assert exp_resp.status_code == 200
    assert "selective_test_rapidocr" in exp_resp.json()

    # Upload a native digital text PDF and confirm instant embedded-text extraction (no OCR call)
    import matplotlib.pyplot as plt

    dig_buf = BytesIO()
    fig = plt.figure(figsize=(4, 2))
    fig.text(0.1, 0.7, "Vendor Invoice: INV-8842")
    fig.text(0.1, 0.4, "Due Date: 2027-02-15")
    fig.savefig(dig_buf, format="pdf")
    plt.close(fig)

    dig_resp = client.post(
        "/api/documents/upload",
        files={"file": ("digital_invoice.pdf", dig_buf.getvalue(), "application/pdf")},
    )
    assert dig_resp.status_code == 202
    dig_ocr = client.get(f"/api/documents/{dig_resp.json()['id']}/pages/1").json()
    assert dig_ocr["quality"]["mean_ocr_confidence"] == 1.0
    assert any("INV-8842" in line["text"] for line in dig_ocr["lines"])

    # Delete uploaded doc cleanly
    del_resp = client.delete(f"/api/documents/{png_doc_id}")
    assert del_resp.status_code == 204
    assert client.get(f"/api/documents/{png_doc_id}").status_code == 404


def test_inference_service_lazy_pipeline_init_does_not_deadlock():
    svc = InferenceService(
        estimator_path=Path("artifacts/models/trustdoc_reliability_rapidocr.joblib"),
        ocr_extractor=RapidOCRExtractor(ocr_callable=lambda _arr: ([], [])),
    )
    pipeline = svc._get_pipeline()
    assert pipeline is not None


def test_recover_interrupted_documents_on_startup(tmp_path: Path):
    storage_dir = tmp_path / "storage"
    app1 = create_app(
        storage_dir=storage_dir,
        inference_service=_make_fake_inference_service(),
        experiments_root=Path("artifacts/experiments"),
        seed_samples=False,
    )
    summary = app1.state.document_service.ingest_upload(
        filename="interrupted.png",
        content_type="image/png",
        data=_create_sample_png_bytes(),
    )
    assert summary.status == "pending"

    # Re-creating the app simulates a server restart leaving an orphaned pending doc
    app2 = create_app(
        storage_dir=storage_dir,
        inference_service=_make_fake_inference_service(),
        experiments_root=Path("artifacts/experiments"),
        seed_samples=False,
    )
    client = TestClient(app2)
    detail = client.get(f"/api/documents/{summary.id}")
    assert detail.status_code == 200
    assert detail.json()["document"]["status"] == "failed"
    assert "interrupted" in (detail.json()["document"]["error_message"] or "").lower()


def test_import_ocr_engine_before_preprocessing_no_circular_import():
    import subprocess
    import sys

    proc = subprocess.run(
        [sys.executable, "-c", "import trustdoc.ocr.engine; import trustdoc.preprocessing.pdf"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr



def test_default_inference_service_thresholds_and_multipage_qa_search(tmp_path: Path):
    svc = InferenceService()
    tau_low, tau_high = svc.get_default_thresholds()
    assert 0.0 < tau_low < tau_high < 1.0

    # Multi-page PDF where Page 1 holds Header/Title and Page 2 holds Total Amount
    rng = np.random.default_rng(7)
    rows = []
    targets = []
    for i in range(60):
        pos = i % 2 == 0
        rows.append(
            {
                "raw_confidence": float(0.95 if pos else 0.15) + float(rng.normal(0, 0.02)),
                "score_margin_sigmoid": float(0.90 if pos else 0.10),
                "has_answer": 1.0 if pos else 0.0,
                "question_token_coverage": float(0.95 if pos else 0.05),
                "question_char_similarity": float(0.90 if pos else 0.15),
                "answer_region_match": float(0.95 if pos else 0.15),
                "qa_spatial_proximity": float(0.85 if pos else 0.05),
                "same_row_or_column": 1.0 if pos else 0.0,
                "nli_entailment": float(0.90 if pos else 0.05),
                "nli_contradiction": float(0.04 if pos else 0.85),
                "nli_support_margin": float(0.86 if pos else -0.80),
                "mean_ocr_confidence": 0.96,
                "low_conf_ratio": 0.01,
                "normalized_sharpness": 0.8,
            }
        )
        targets.append(1 if pos else 0)

    est = MultiSignalReliabilityEstimator(ALL_SIGNAL_COLUMNS, c=10.0).fit(
        pd.DataFrame(rows), np.asarray(targets)
    )
    call_idx = {"count": 0}

    def mp_ocr(_arr):
        call_idx["count"] += 1
        if call_idx["count"] % 2 == 1:
            return ([([[20, 30], [220, 30], [220, 60], [20, 60]], "Cover Sheet", 0.97)], [0.01])
        return (
            [
                ([[20, 40], [180, 40], [180, 70], [20, 70]], "Total Amount:", 0.97),
                ([[200, 40], [340, 40], [340, 70], [200, 70]], "$425.00", 0.98),
            ],
            [0.01],
        )

    ocr_ext = RapidOCRExtractor(ocr_callable=mp_ocr)
    nli = NLIVerifier(
        score_callable=lambda pairs: [
            (0.93, 0.02) if "$425.00" in p else (0.05, 0.85) for p, _ in pairs
        ]
    )
    pipe = TrustDocPipeline(
        reliability_estimator=est,
        ocr_extractor=ocr_ext,
        qa_model=object(),
        nli_verifier=nli,
    )

    def mp_qa(ex, retrieved, _w, _h):
        page_text = " ".join(r.region.text for r in retrieved)
        if "$425.00" in page_text and "Total Amount" in ex.question:
            return QAPrediction(
                example_id=ex.example_id,
                document_id=ex.document_id,
                question=ex.question,
                predicted_answer="$425.00",
                confidence=0.96,
                score_margin=3.0,
                retrieved_regions=retrieved,
                latency_ms=2.0,
            )
        return QAPrediction(
            example_id=ex.example_id,
            document_id=ex.document_id,
            question=ex.question,
            predicted_answer="",
            confidence=0.05,
            score_margin=-2.0,
            retrieved_regions=retrieved,
            latency_ms=2.0,
        )

    mp_svc = InferenceService(ocr_extractor=ocr_ext, pipeline=pipe, qa_callable=mp_qa)
    app = create_app(
        storage_dir=tmp_path / "mp_storage",
        inference_service=mp_svc,
        experiments_root=Path("artifacts/experiments"),
        seed_samples=False,
    )
    client = TestClient(app)

    pdf_resp = client.post(
        "/api/documents/upload",
        files={"file": ("multipage.pdf", _create_sample_pdf_bytes(), "application/pdf")},
    )
    assert pdf_resp.status_code == 202
    doc_id = pdf_resp.json()["id"]

    page2_data = client.get(f"/api/documents/{doc_id}/pages/2").json()
    assert len(page2_data["key_value_pairs"]) == 1
    assert page2_data["key_value_pairs"][0]["key"] == "Total Amount"

    # Cross-page search (`page_number: None`) should locate the answer on Page 2 automatically
    qa_resp = client.post(
        f"/api/documents/{doc_id}/qa",
        json={"question": "What is the Total Amount?", "page_number": None},
    )
    assert qa_resp.status_code == 200
    body = qa_resp.json()
    assert body["page_number"] == 2
    assert body["decision"] == "ANSWER"
    assert body["predicted_answer"] == "$425.00"

    # Multi-page summary
    sum_resp = client.post(
        f"/api/documents/{doc_id}/qa",
        json={"question": "Summarize this document", "page_number": None},
    )
    assert sum_resp.status_code == 200
    assert "Multi-Page Document Overview" in sum_resp.json()["conversational_reply"]

    # Clear QA history endpoint
    clr_resp = client.delete(f"/api/documents/{doc_id}/qa")
    assert clr_resp.status_code == 204
    assert len(client.get(f"/api/documents/{doc_id}").json()["qa_history"]) == 0
