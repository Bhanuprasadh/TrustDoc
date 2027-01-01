from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from trustdoc.datasets.funsd import FUNSDDocument
from trustdoc.ocr import (
    RapidOCRExtractor,
    box_iou,
    evaluate_ocr_against_funsd,
    heal_ocr_text,
    levenshtein_distance,
    normalized_levenshtein_similarity,
    quad_to_bbox,
    reconstruct_ocr_document,
    sort_reading_order,
    summarize_ocr_confidence,
)
from trustdoc.preprocessing import (
    apply_synthetic_degradation,
    compute_image_quality,
    extract_pdf_pages,
    load_grayscale_image,
)
from trustdoc.schemas import (
    BoundingBox,
    DocumentQualityMetrics,
    OCRDocumentResult,
    OCRLine,
)


def test_bounding_box_validation_and_geometry():
    box = BoundingBox(x1=10, y1=20, x2=50, y2=40)
    assert box.width == 40
    assert box.height == 20
    assert box.area == 800
    assert box.center == (30.0, 30.0)
    assert box.to_list() == [10, 20, 50, 40]

    with pytest.raises(ValueError):
        BoundingBox(x1=20, y1=10, x2=20, y2=30)
    with pytest.raises(ValueError):
        BoundingBox(x1=10, y1=30, x2=20, y2=20)


def test_compute_image_quality_and_degradation():
    rng = np.random.default_rng(42)
    img = np.full((120, 160, 3), 240, dtype=np.uint8)
    img[30:50, 40:120] = 20  # sharp dark text block

    sharp = compute_image_quality(img)
    blurred = apply_synthetic_degradation(img, mode="blur", severity=2.0, seed=42)
    blur_metrics = compute_image_quality(blurred)

    assert sharp["width"] == 160
    assert sharp["height"] == 120
    assert sharp["laplacian_variance"] > blur_metrics["laplacian_variance"]
    assert 0.0 < sharp["foreground_ratio"] < 0.5

    noisy = apply_synthetic_degradation(img, mode="gaussian_noise", severity=1.0, seed=42)
    downscaled = apply_synthetic_degradation(img, mode="downscale", severity=2.0, seed=42)
    assert noisy.shape == img.shape
    assert downscaled.shape == img.shape

    gray = load_grayscale_image(Image.fromarray(img))
    assert gray.shape == (120, 160)
    assert rng.integers(0, 10) >= 0


def test_quad_to_bbox_and_reading_order():
    bbox = quad_to_bbox([[-2.0, 5.2], [50.8, 5.0], [51.0, 25.1], [0.0, 25.0]], 100, 100)
    assert bbox is not None
    assert bbox.to_list() == [0, 5, 51, 26]

    lines = [
        OCRLine(text="right", box=BoundingBox(x1=100, y1=12, x2=150, y2=28), confidence=0.9),
        OCRLine(text="bottom", box=BoundingBox(x1=10, y1=60, x2=80, y2=80), confidence=0.8),
        OCRLine(text="left", box=BoundingBox(x1=10, y1=10, x2=60, y2=26), confidence=0.95),
    ]
    ordered = sort_reading_order(lines, y_tolerance=10.0)
    assert [line.text for line in ordered] == ["left", "right", "bottom"]

    stats = summarize_ocr_confidence(ordered, low_conf_threshold=0.85)
    assert stats["ocr_line_count"] == 3
    assert stats["low_conf_ratio"] == pytest.approx(1 / 3)


def test_rapidocr_extractor_with_mock_callable(tmp_path):
    img_path = tmp_path / "doc.png"
    arr = np.full((100, 200, 3), 255, dtype=np.uint8)
    arr[20:40, 20:100] = 0
    Image.fromarray(arr).save(img_path)

    def fake_ocr(_inp):
        return (
            [
                [[[20, 20], [100, 20], [100, 40], [20, 40]], "Invoice No:", 0.92],
                [[[110, 22], [180, 22], [180, 40], [110, 40]], "12345", 0.65],
                [[[0, 0], [5, 0], [5, 5], [0, 5]], "   ", 0.99],
            ],
            [0.01, 0.01, 0.01],
        )

    extractor = RapidOCRExtractor(low_conf_threshold=0.7, ocr_callable=fake_ocr)
    result = extractor.extract(img_path, document_id="doc_001")

    assert result.document_id == "doc_001"
    assert len(result.lines) == 2
    assert [line.text for line in result.lines] == ["Invoice No:", "12345"]
    assert result.quality.low_conf_ratio == pytest.approx(0.5)
    assert result.quality.mean_ocr_confidence == pytest.approx((0.92 + 0.65) / 2)


def test_ocr_alignment_and_levenshtein(tmp_path):
    assert levenshtein_distance("kitten", "sitting") == 3
    assert normalized_levenshtein_similarity("Invoice:", "invoice:") == pytest.approx(1.0)
    assert box_iou(BoundingBox(x1=0, y1=0, x2=10, y2=10), BoundingBox(x1=5, y1=0, x2=15, y2=10)) == pytest.approx(1 / 3)

    img_path = tmp_path / "sample.png"
    Image.new("RGB", (200, 200), color="white").save(img_path)
    funsd_doc = FUNSDDocument(
        document_id="sample",
        split="train",
        image_path=img_path,
        annotation_path=Path("sample.json"),
        width=200,
        height=200,
        entities=[
            {"id": 0, "text": "Name:", "box": [10, 10, 70, 30], "label": "question", "words": [], "linking": []},
            {"id": 1, "text": "", "box": [10, 40, 30, 50], "label": "other", "words": [], "linking": []},
            {"id": 2, "text": "Missed Text", "box": [10, 100, 90, 120], "label": "answer", "words": [], "linking": []},
        ],
    )
    ocr_doc = RapidOCRExtractor(
        ocr_callable=lambda _: (
            [[[[10, 10], [70, 10], [70, 30], [10, 30]], "Name:", 0.98]],
            [0.01, 0.0, 0.01],
        )
    ).extract(img_path, document_id="sample")

    metrics = evaluate_ocr_against_funsd(ocr_doc, funsd_doc)
    assert metrics["non_empty_entities"] == 2
    assert metrics["matched_entities"] == 1
    assert metrics["entity_detection_recall"] == pytest.approx(0.5)
    assert metrics["exact_match_rate"] == pytest.approx(0.5)


def test_heal_ocr_text_and_reconstruct_fragments():
    assert heal_ocr_text("12/ 10/ 96") == "12/10/96"
    assert heal_ocr_text("917- 663- 5593") == "917-663-5593"
    assert heal_ocr_text("FAX NOv :") == "FAX NO.:"

    doc = OCRDocumentResult(
        document_id="frag",
        width=500,
        height=300,
        lines=[
            OCRLine(text="917-", box=BoundingBox(x1=20, y1=40, x2=60, y2=60), confidence=0.80),
            OCRLine(text="663-5593", box=BoundingBox(x1=68, y1=41, x2=150, y2=61), confidence=0.90),
        ],
        quality=DocumentQualityMetrics(
            width=500,
            height=300,
            laplacian_variance=2000.0,
            mean_intensity=240.0,
            contrast_std=30.0,
            foreground_ratio=0.05,
            ocr_line_count=2,
            mean_ocr_confidence=0.85,
            min_ocr_confidence=0.80,
            low_conf_ratio=0.0,
        ),
        runtime_seconds=0.1,
    )
    reconstructed = reconstruct_ocr_document(doc)
    assert len(reconstructed.lines) == 1
    assert reconstructed.lines[0].text == "917-663-5593"
    assert reconstructed.lines[0].box.x1 == 20 and reconstructed.lines[0].box.x2 == 150


def test_extract_pdf_pages_digital_vs_scanned(tmp_path):
    import matplotlib.pyplot as plt

    digital_pdf = tmp_path / "digital.pdf"
    fig = plt.figure(figsize=(4, 2))
    fig.text(0.1, 0.7, "Contract Reference: ABC-900")
    fig.text(0.1, 0.4, "Approved Date: 01/01/2027")
    fig.savefig(digital_pdf, format="pdf")
    plt.close(fig)

    pages = extract_pdf_pages(digital_pdf, tmp_path / "out_digital", doc_id="dig")
    assert len(pages) == 1
    page_path, native_ocr = pages[0]
    assert page_path.is_file()
    assert native_ocr is not None
    assert native_ocr.quality.mean_ocr_confidence == pytest.approx(1.0)
    assert any("Contract Reference" in line.text for line in native_ocr.lines)

    scanned_pdf = tmp_path / "scanned.pdf"
    Image.new("RGB", (300, 200), (255, 255, 255)).save(scanned_pdf, format="PDF")
    scanned_pages = extract_pdf_pages(scanned_pdf, tmp_path / "out_scanned", doc_id="scan")
    assert len(scanned_pages) == 1
    assert scanned_pages[0][1] is None


def test_extract_key_value_pairs_multicolumn_form():
    from trustdoc.ocr.reconstruction import extract_key_value_pairs

    doc = OCRDocumentResult(
        document_id="form_grid",
        width=800,
        height=400,
        lines=[
            OCRLine(text="Course", box=BoundingBox(x1=95, y1=50, x2=146, y2=68), confidence=1.0),
            OCRLine(text="CSM", box=BoundingBox(x1=194, y1=50, x2=233, y2=68), confidence=1.0),
            OCRLine(text="Join Date", box=BoundingBox(x1=95, y1=90, x2=163, y2=108), confidence=1.0),
            OCRLine(text="Address", box=BoundingBox(x1=307, y1=90, x2=366, y2=108), confidence=1.0),
            OCRLine(text="Rank : 78041", box=BoundingBox(x1=307, y1=130, x2=410, y2=148), confidence=1.0),
        ],
        quality=DocumentQualityMetrics(
            width=800,
            height=400,
            laplacian_variance=3000.0,
            mean_intensity=245.0,
            contrast_std=25.0,
            foreground_ratio=0.05,
            ocr_line_count=5,
            mean_ocr_confidence=1.0,
            min_ocr_confidence=1.0,
            low_conf_ratio=0.0,
        ),
        runtime_seconds=0.01,
    )
    pairs = {p["key"]: p["value"] for p in extract_key_value_pairs(doc)}
    assert pairs["Course"] == "CSM"
    assert pairs["Rank"] == "78041"
    assert "Join Date" not in pairs
