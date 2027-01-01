import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from trustdoc.cli import main as cli_main
from trustdoc.core import ALL_SIGNAL_COLUMNS, MultiSignalReliabilityEstimator
from trustdoc.ocr import RapidOCRExtractor
from trustdoc.pipeline import TrustDocPipeline, render_evidence_overlay
from trustdoc.schemas import QAPrediction, VerificationSignals
from trustdoc.verification import NLIVerifier


def _fit_synthetic_estimator() -> MultiSignalReliabilityEstimator:
    rng = np.random.default_rng(42)
    rows = []
    labels = []
    for i in range(40):
        is_pos = i % 2 == 0
        sig = VerificationSignals(
            raw_confidence=0.90 if is_pos else 0.55,
            score_margin_sigmoid=0.88 if is_pos else 0.45,
            has_answer=1.0,
            question_token_coverage=0.95 if is_pos else float(rng.uniform(0.0, 0.2)),
            question_char_similarity=0.95 if is_pos else 0.20,
            answer_region_match=0.95 if is_pos else 0.40,
            qa_spatial_proximity=0.90 if is_pos else 0.10,
            same_row_or_column=1.0 if is_pos else 0.0,
            nli_entailment=0.90 if is_pos else 0.10,
            nli_contradiction=0.05 if is_pos else 0.70,
            nli_support_margin=0.85 if is_pos else -0.60,
            mean_ocr_confidence=0.95,
            low_conf_ratio=0.02,
            normalized_sharpness=0.85,
        )
        rows.append(sig.model_dump())
        labels.append(1 if is_pos else 0)
    return MultiSignalReliabilityEstimator(feature_columns=ALL_SIGNAL_COLUMNS).fit(
        pd.DataFrame(rows), np.asarray(labels)
    )


def test_end_to_end_pipeline_answer_and_abstain(tmp_path):
    img_path = tmp_path / "invoice.png"
    arr = np.full((200, 300, 3), 255, dtype=np.uint8)
    arr[40:60, 20:110] = 20
    arr[40:60, 140:240] = 20
    Image.fromarray(arr).save(img_path)

    ocr = RapidOCRExtractor(
        ocr_callable=lambda _: (
            [
                [[[20, 40], [110, 40], [110, 60], [20, 60]], "Invoice Date:", 0.96],
                [[[140, 40], [240, 40], [240, 60], [140, 60]], "2026-05-12", 0.94],
            ],
            [0.01, 0.01, 0.01],
        )
    )
    nli = NLIVerifier(
        score_callable=lambda pairs: [
            (0.92, 0.03) if "2026-05-12" in h and "Invoice Date" in h else (0.08, 0.75)
            for _, h in pairs
        ]
    )

    estimator = _fit_synthetic_estimator()
    est_path = tmp_path / "est.joblib"
    pipeline = TrustDocPipeline(
        reliability_estimator=estimator,
        ocr_extractor=ocr,
        qa_model=object(),
        nli_verifier=nli,
        tau_low=0.35,
        tau_high=0.65,
    )
    pipeline.save_estimator(est_path)
    loaded_est, t_low, t_high = TrustDocPipeline.load_estimator(est_path)
    assert t_low == 0.35 and t_high == 0.65
    pipeline.reliability_estimator = loaded_est

    # 1. Answerable query
    ans_resp = pipeline.run_on_image(
        img_path,
        "What is the Invoice Date?",
        qa_callable=lambda ex, regs, _w, _h: QAPrediction(
            example_id=ex.example_id,
            document_id=ex.document_id,
            question=ex.question,
            predicted_answer="2026-05-12",
            confidence=0.92,
            score_margin=2.4,
            retrieved_regions=regs,
            latency_ms=5.0,
        ),
    )
    assert ans_resp.decision_record.decision == "ANSWER"
    assert ans_resp.decision_record.predicted_answer == "2026-05-12"
    assert ans_resp.anchor_box is not None and ans_resp.answer_box is not None

    overlay_path = tmp_path / "overlay.png"
    render_evidence_overlay(img_path, ans_resp, overlay_path)
    assert overlay_path.is_file()

    # 2. Unanswerable hallucinated query
    unans_resp = pipeline.run_on_image(
        img_path,
        "What is the Author Signature?",
        qa_callable=lambda ex, regs, _w, _h: QAPrediction(
            example_id=ex.example_id,
            document_id=ex.document_id,
            question=ex.question,
            predicted_answer="Hallucinated Name",
            confidence=0.55,
            score_margin=0.2,
            retrieved_regions=regs,
            latency_ms=5.0,
        ),
    )
    assert unans_resp.decision_record.decision == "ABSTAIN"
    assert unans_resp.decision_record.predicted_answer == ""
    assert "weak_question_grounding" in unans_resp.decision_record.reasons


def test_cli_smoke_with_real_estimator_if_present(tmp_path, capsys):
    est_path = Path("artifacts/models/trustdoc_reliability_rapidocr.joblib")
    sample_img = Path("data/raw/funsd/dataset/training_data/images/0001438955.png")
    if not est_path.is_file() or not sample_img.is_file():
        return

    overlay = tmp_path / "cli_overlay.png"
    rc = cli_main(
        [
            "--image",
            str(sample_img),
            "--question",
            "What is the Title?",
            "--estimator",
            str(est_path),
            "--overlay-out",
            str(overlay),
        ]
    )
    assert rc == 0
    assert overlay.is_file()
    payload = json.loads(capsys.readouterr().out)
    assert payload["decision_record"]["decision"] in {"ANSWER", "REVIEW", "ABSTAIN"}
