import io
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

from trustdoc.ocr.engine import RapidOCRExtractor
from trustdoc.schemas.document import BoundingBox, OCRDocumentResult
from trustdoc.schemas.qa import DocumentRegion, QAExample

_WORD_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "what",
        "which",
        "when",
        "where",
        "whom",
        "whose",
        "with",
        "from",
        "that",
        "this",
        "there",
        "these",
        "those",
        "have",
        "been",
        "were",
        "does",
        "name",
        "date",
        "total",
        "number",
        "amount",
        "many",
        "much",
        "percent",
        "percentage",
        "given",
        "shown",
        "listed",
        "document",
        "page",
        "report",
        "table",
    }
)

CORD_FIELD_SPECS: tuple[tuple[str, str, str, str, tuple[str, ...]], ...] = (
    ("total", "total_price", "What is the total price?", "total price", ("total",)),
    ("sub_total", "subtotal_price", "What is the subtotal price?", "subtotal", ("subtotal", "sub total")),
    ("sub_total", "tax_price", "What is the tax amount?", "tax", ("tax", "ppn", "vat", "pb1")),
    ("total", "cashprice", "What is the cash amount paid?", "cash", ("cash", "tunai")),
    ("total", "changeprice", "What is the change amount?", "change", ("change", "kembali")),
    (
        "total",
        "creditcardprice",
        "What is the credit card amount?",
        "credit card",
        ("credit", "card", "visa", "master", "debit"),
    ),
)


@dataclass(frozen=True)
class ExternalDocumentRecord:
    """Loaded document image + oracle regions + text metadata from an external dataset."""

    document_id: str
    width: int
    height: int
    oracle_regions: list[DocumentRegion]
    full_text_lower: str
    image_bytes: bytes | None = None


def _clamp_box(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    width: int,
    height: int,
    min_height: int = 8,
) -> BoundingBox | None:
    ix1 = max(0, min(width - 1, int(np.floor(x1))))
    iy1 = max(0, min(height - 1, int(np.floor(y1))))
    ix2 = max(ix1 + 1, min(width, int(np.ceil(x2))))
    iy2 = max(iy1 + min_height, min(height, int(np.ceil(y2))))
    if ix2 <= ix1 or iy2 <= iy1:
        return None
    return BoundingBox(x1=ix1, y1=iy1, x2=ix2, y2=iy2)


def _group_word_boxes_to_regions(
    document_id: str,
    words: Sequence[str],
    norm_boxes: Sequence[Sequence[float]],
    width: int,
    height: int,
) -> list[DocumentRegion]:
    """Group word-level 0..1000 boxes into clean reading-order line/phrase regions."""
    word_items: list[tuple[str, BoundingBox]] = []
    min_h = max(8, round(0.012 * height))
    for w_raw, box in zip(words, norm_boxes, strict=False):
        txt = str(w_raw).strip()
        if not txt or len(box) < 4:
            continue
        x1 = float(box[0]) * width / 1000.0
        y1 = float(box[1]) * height / 1000.0
        x2 = float(box[2]) * width / 1000.0
        y2 = float(box[3]) * height / 1000.0
        bbox = _clamp_box(x1, y1, x2, y2, width, height, min_height=min_h)
        if bbox is not None:
            word_items.append((txt, bbox))

    if not word_items:
        return []

    word_items.sort(key=lambda it: (it[1].y1, it[1].x1))
    grouped_words: list[list[tuple[str, BoundingBox]]] = []
    y_tol = max(10.0, 0.01 * height)
    x_gap_tol = max(25.0, 0.03 * width)

    for word, wbox in word_items:
        if not grouped_words:
            grouped_words.append([(word, wbox)])
            continue
        prev_phrase = grouped_words[-1]
        _, prev_box = prev_phrase[-1]
        row_y = float(np.mean([b.center[1] for _, b in prev_phrase]))
        same_row = abs(wbox.center[1] - row_y) <= y_tol
        close_x = -8.0 <= (wbox.x1 - prev_box.x2) <= x_gap_tol
        if same_row and close_x:
            prev_phrase.append((word, wbox))
        else:
            grouped_words.append([(word, wbox)])

    regions: list[DocumentRegion] = []
    for idx, phrase in enumerate(grouped_words):
        text = " ".join(w for w, _ in phrase)
        boxes = [b for _, b in phrase]
        union_box = BoundingBox(
            x1=min(b.x1 for b in boxes),
            y1=min(b.y1 for b in boxes),
            x2=max(b.x2 for b in boxes),
            y2=max(b.y2 for b in boxes),
        )
        regions.append(
            DocumentRegion(
                region_id=f"{document_id}_ora_{idx}",
                document_id=document_id,
                text=text,
                box=union_box,
                source="oracle",
                ocr_confidence=1.0,
            )
        )
    return regions


def load_docvqa_ood_benchmark(
    parquet_path: Path,
    unanswerable_ratio: float = 0.35,
    seed: int = 42,
    include_images: bool = False,
    max_docs: int | None = None,
    id_prefix: str = "docvqa_",
    exclude_raw_ids: set[str] | None = None,
) -> tuple[list[ExternalDocumentRecord], list[QAExample]]:
    """Build DocVQA OOD documents and answerable + cross-document unanswerable QA pairs."""
    df = pd.read_parquet(parquet_path)
    docs_by_id: dict[str, ExternalDocumentRecord] = {}
    answerable: list[QAExample] = []

    for row_idx, row in df.iterrows():
        raw_id = str(row.get("id", f"docvqa_{row_idx}")).strip() or f"docvqa_{row_idx}"
        if exclude_raw_ids and raw_id in exclude_raw_ids:
            continue
        doc_id = f"{id_prefix}{raw_id}"
        if doc_id not in docs_by_id and max_docs is not None and len(docs_by_id) >= max_docs:
            continue
        img_payload = row["image"]
        img_bytes = img_payload["bytes"] if isinstance(img_payload, dict) else bytes(img_payload)
        with Image.open(io.BytesIO(img_bytes)) as img:
            width, height = img.size

        raw_words = row.get("words")
        raw_boxes = row.get("bounding_boxes")
        words_list = list(raw_words) if raw_words is not None else []
        boxes_list = list(raw_boxes) if raw_boxes is not None else []
        regions = _group_word_boxes_to_regions(doc_id, words_list, boxes_list, width, height)
        full_text_lower = " ".join(r.text.lower() for r in regions)
        docs_by_id[doc_id] = ExternalDocumentRecord(
            document_id=doc_id,
            width=width,
            height=height,
            oracle_regions=regions,
            full_text_lower=full_text_lower,
            image_bytes=img_bytes if include_images else None,
        )

        q_field = row["query"]
        q_text = str(q_field.get("en", "") if isinstance(q_field, dict) else q_field).strip()
        raw_answers = row.get("answers")
        answers = [str(a).strip() for a in (raw_answers if raw_answers is not None else []) if str(a).strip()]
        if not q_text or not answers:
            continue

        answerable.append(
            QAExample(
                example_id=f"{doc_id}_q",
                document_id=doc_id,
                question=q_text,
                question_text_raw=q_text,
                answers=answers,
                is_answerable=True,
                question_box=None,
                answer_boxes=[],
            )
        )

    docs = list(docs_by_id.values())
    if unanswerable_ratio <= 0.0 or len(docs) < 2 or not answerable:
        return docs, answerable

    rng = np.random.default_rng(seed)
    n_unans = round(len(answerable) * unanswerable_ratio / (1.0 - unanswerable_ratio))
    pool = list(answerable)
    rng.shuffle(pool)
    doc_ids = [d.document_id for d in docs]

    unanswerable: list[QAExample] = []
    idx = 0
    attempts = 0
    max_attempts = max(n_unans * 25, 200)

    while len(unanswerable) < n_unans and attempts < max_attempts:
        src = pool[idx % len(pool)]
        idx += 1
        attempts += 1

        target_id = str(rng.choice(doc_ids))
        if target_id == src.document_id:
            continue

        target_text = docs_by_id[target_id].full_text_lower
        q_keywords = {
            tok for tok in _WORD_RE.findall(src.question.lower()) if len(tok) >= 4 and tok not in _STOPWORDS
        }
        ans_keywords = {
            tok
            for ans in src.answers
            for tok in _WORD_RE.findall(ans.lower())
            if len(tok) >= 4 and tok not in _STOPWORDS
        }
        if not q_keywords:
            continue
        if any(kw in target_text for kw in q_keywords | ans_keywords):
            continue

        unanswerable.append(
            QAExample(
                example_id=f"{target_id}_unans_{len(unanswerable)}",
                document_id=target_id,
                question=src.question,
                question_text_raw=src.question,
                answers=[],
                is_answerable=False,
                question_box=None,
                answer_boxes=[],
                unanswerable_reason=f"cross_doc_swap_from_{src.document_id}",
            )
        )

    return docs, answerable + unanswerable


def load_cord_ood_benchmark(
    parquet_path: Path,
    unanswerable_ratio: float = 0.35,
    seed: int = 42,
    include_images: bool = False,
    max_docs: int | None = None,
    id_prefix: str = "cord_",
) -> tuple[list[ExternalDocumentRecord], list[QAExample]]:
    """Build CORD receipt OOD documents with natively present and absent field QA pairs."""
    df = pd.read_parquet(parquet_path)
    if max_docs is not None and len(df) > max_docs:
        df = df.iloc[:max_docs]
    docs: list[ExternalDocumentRecord] = []
    answerable: list[QAExample] = []
    absent_candidates: list[QAExample] = []

    for row_idx, row in df.iterrows():
        doc_id = f"{id_prefix}{row_idx:04d}"
        img_payload = row["image"]
        img_bytes = img_payload["bytes"] if isinstance(img_payload, dict) else bytes(img_payload)
        with Image.open(io.BytesIO(img_bytes)) as img:
            width, height = img.size

        gt_data: dict[str, Any] = json.loads(str(row["ground_truth"]))
        regions: list[DocumentRegion] = []
        category_boxes: dict[str, list[BoundingBox]] = {}

        for l_idx, vline in enumerate(gt_data.get("valid_line", [])):
            words = vline.get("words", [])
            text = " ".join(str(w.get("text", "")).strip() for w in words if str(w.get("text", "")).strip())
            if not text:
                continue
            xs1: list[float] = []
            ys1: list[float] = []
            xs2: list[float] = []
            ys2: list[float] = []
            for w in words:
                q = w.get("quad", {})
                if not q:
                    continue
                xs = [float(q.get(k, 0.0)) for k in ("x1", "x2", "x3", "x4")]
                ys = [float(q.get(k, 0.0)) for k in ("y1", "y2", "y3", "y4")]
                xs1.append(min(xs))
                xs2.append(max(xs))
                ys1.append(min(ys))
                ys2.append(max(ys))
            if not xs1:
                continue
            bbox = _clamp_box(min(xs1), min(ys1), max(xs2), max(ys2), width, height, min_height=4)
            if bbox is None:
                continue
            regions.append(
                DocumentRegion(
                    region_id=f"{doc_id}_ora_{l_idx}",
                    document_id=doc_id,
                    text=text,
                    box=bbox,
                    source="oracle",
                    ocr_confidence=1.0,
                )
            )
            cat = str(vline.get("category", "")).strip()
            if cat:
                category_boxes.setdefault(cat, []).append(bbox)

        regions.sort(key=lambda r: (r.box.y1, r.box.x1))
        full_text_lower = " ".join(r.text.lower() for r in regions)
        docs.append(
            ExternalDocumentRecord(
                document_id=doc_id,
                width=width,
                height=height,
                oracle_regions=regions,
                full_text_lower=full_text_lower,
                image_bytes=img_bytes if include_images else None,
            )
        )

        gt_parse = gt_data.get("gt_parse", {})
        for sec, field, prompt, raw_label, absent_guard_terms in CORD_FIELD_SPECS:
            sec_dict = gt_parse.get(sec, {})
            val = sec_dict.get(field) if isinstance(sec_dict, dict) else None
            val_str = str(val).strip() if isinstance(val, str) else ""
            cat_key = f"{sec}.{field}"
            if val_str:
                answerable.append(
                    QAExample(
                        example_id=f"{doc_id}_{field}",
                        document_id=doc_id,
                        question=prompt,
                        question_text_raw=raw_label,
                        answers=[val_str],
                        is_answerable=True,
                        question_box=None,
                        answer_boxes=category_boxes.get(cat_key, []),
                    )
                )
            elif not any(term in full_text_lower for term in absent_guard_terms):
                absent_candidates.append(
                    QAExample(
                        example_id=f"{doc_id}_unans_{field}",
                        document_id=doc_id,
                        question=prompt,
                        question_text_raw=raw_label,
                        answers=[],
                        is_answerable=False,
                        question_box=None,
                        answer_boxes=[],
                        unanswerable_reason=f"absent_receipt_field_{cat_key}",
                    )
                )

    if unanswerable_ratio <= 0.0 or not answerable or not absent_candidates:
        return docs, answerable

    rng = np.random.default_rng(seed)
    n_unans = min(
        len(absent_candidates),
        round(len(answerable) * unanswerable_ratio / (1.0 - unanswerable_ratio)),
    )
    chosen_indices = sorted(rng.choice(len(absent_candidates), size=n_unans, replace=False).tolist())
    selected_unans = [absent_candidates[i] for i in chosen_indices]
    return docs, answerable + selected_unans


def cache_external_ocr_results(
    docs: Sequence[ExternalDocumentRecord],
    output_json_path: Path,
    ocr_extractor: RapidOCRExtractor | None = None,
) -> list[OCRDocumentResult]:
    """Run RapidOCR once over external dataset document images and cache OCR JSON."""
    extractor = ocr_extractor or RapidOCRExtractor()
    results: list[OCRDocumentResult] = []
    for doc in docs:
        if doc.image_bytes is None:
            raise ValueError(f"Document {doc.document_id} loaded without image_bytes")
        with Image.open(io.BytesIO(doc.image_bytes)) as img:
            results.append(extractor.extract(img.convert("RGB"), document_id=doc.document_id))

    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    payload = [item.model_dump(mode="json") for item in results]
    output_json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return results
