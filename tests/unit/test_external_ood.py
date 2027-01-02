import io
import json
from pathlib import Path

import pandas as pd
from PIL import Image

from trustdoc.datasets.external_ood import (
    load_cord_ood_benchmark,
    load_docvqa_ood_benchmark,
)


def _png_bytes(width: int = 200, height: int = 120) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), (255, 255, 255)).save(buf, format="PNG")
    return buf.getvalue()


def test_load_cord_ood_benchmark_with_present_and_absent_fields(tmp_path: Path):
    img_bytes = _png_bytes()
    rows = [
        {
            "image": {"bytes": img_bytes},
            "ground_truth": json.dumps(
                {
                    "gt_parse": {
                        "total": {"total_price": "50.000", "cashprice": "50.000"},
                        "sub_total": {},
                    },
                    "valid_line": [
                        {
                            "category": "total.total_price",
                            "words": [
                                {"text": "TOTAL", "quad": {"x1": 10, "x2": 60, "y1": 20, "y2": 40, "x3": 60, "x4": 10, "y3": 40, "y4": 20}},
                                {"text": "50.000", "quad": {"x1": 100, "x2": 160, "y1": 20, "y2": 40, "x3": 160, "x4": 100, "y3": 40, "y4": 20}},
                            ],
                        }
                    ],
                }
            ),
        },
        {
            "image": {"bytes": img_bytes},
            "ground_truth": json.dumps(
                {
                    "gt_parse": {
                        "total": {"total_price": "20.000"},
                        "sub_total": {"tax_price": "2.000"},
                    },
                    "valid_line": [
                        {
                            "category": "sub_total.tax_price",
                            "words": [
                                {"text": "TAX", "quad": {"x1": 10, "x2": 45, "y1": 50, "y2": 70, "x3": 45, "x4": 10, "y3": 70, "y4": 50}},
                                {"text": "2.000", "quad": {"x1": 100, "x2": 150, "y1": 50, "y2": 70, "x3": 150, "x4": 100, "y3": 70, "y4": 50}},
                            ],
                        }
                    ],
                }
            ),
        },
    ]
    pq_path = tmp_path / "cord.parquet"
    pd.DataFrame(rows).to_parquet(pq_path)

    docs, examples = load_cord_ood_benchmark(pq_path, unanswerable_ratio=0.35, seed=42)
    assert len(docs) == 2
    ans = [e for e in examples if e.is_answerable]
    unans = [e for e in examples if not e.is_answerable]
    assert len(ans) == 4
    assert len(unans) >= 1
    assert all(e.unanswerable_reason and e.unanswerable_reason.startswith("absent_receipt_field_") for e in unans)


def test_load_docvqa_ood_benchmark_with_keyword_isolated_swaps(tmp_path: Path):
    img_bytes = _png_bytes(400, 300)
    rows = [
        {
            "id": "doc_a",
            "image": {"bytes": img_bytes},
            "query": {"en": "What is the cigarette brand tested?"},
            "answers": ["Camel Menthol"],
            "words": ["Brand", "Camel", "Menthol"],
            "bounding_boxes": [[10.0, 20.0, 80.0, 20.0], [100.0, 20.0, 200.0, 20.0], [210.0, 20.0, 320.0, 20.0]],
        },
        {
            "id": "doc_b",
            "image": {"bytes": img_bytes},
            "query": {"en": "What is the annual budget summary value?"},
            "answers": ["$950.00"],
            "words": ["Annual", "Budget", "Summary", "$950.00"],
            "bounding_boxes": [[10.0, 40.0, 90.0, 40.0], [100.0, 40.0, 190.0, 40.0], [200.0, 40.0, 310.0, 40.0], [320.0, 40.0, 420.0, 40.0]],
        },
    ]
    pq_path = tmp_path / "docvqa.parquet"
    pd.DataFrame(rows).to_parquet(pq_path)

    docs, examples = load_docvqa_ood_benchmark(pq_path, unanswerable_ratio=0.35, seed=42)
    assert len(docs) == 2
    assert all(len(d.oracle_regions) >= 1 for d in docs)
    ans = [e for e in examples if e.is_answerable]
    unans = [e for e in examples if not e.is_answerable]
    assert len(ans) == 2
    assert len(unans) == 1
    assert unans[0].document_id != ans[0].document_id or "cigarette" not in docs[1].full_text_lower
