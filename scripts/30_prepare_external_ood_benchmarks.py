import json
from pathlib import Path
from time import perf_counter

from trustdoc.datasets.external_ood import (
    cache_external_ocr_results,
    load_cord_ood_benchmark,
    load_docvqa_ood_benchmark,
)
from trustdoc.ocr.engine import RapidOCRExtractor


def _save_metadata_json(
    out_dir: Path,
    dataset_name: str,
    docs,
    examples,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    oracle_payload = [
        {
            "document_id": d.document_id,
            "width": d.width,
            "height": d.height,
            "oracle_regions": [r.model_dump(mode="json") for r in d.oracle_regions],
        }
        for d in docs
    ]
    (out_dir / "oracle_regions.json").write_text(
        json.dumps(oracle_payload, indent=2), encoding="utf-8"
    )
    (out_dir / "qa_examples.json").write_text(
        json.dumps([ex.model_dump(mode="json") for ex in examples], indent=2),
        encoding="utf-8",
    )
    n_ans = sum(1 for ex in examples if ex.is_answerable)
    n_unans = len(examples) - n_ans
    print(
        f"[{dataset_name}] docs={len(docs)} | qa={len(examples)} "
        f"(answerable={n_ans}, unanswerable={n_unans})"
    )


def main() -> None:
    t0 = perf_counter()
    ocr_extractor = RapidOCRExtractor()

    cord_docs, cord_examples = load_cord_ood_benchmark(
        Path("data/raw/cord/cord_test.parquet"),
        unanswerable_ratio=0.35,
        seed=42,
        include_images=True,
    )
    cord_out = Path("data/processed/cord_ood")
    _save_metadata_json(cord_out, "CORD-v2 test", cord_docs, cord_examples)
    cord_ocr = cache_external_ocr_results(
        cord_docs, cord_out / "test_ocr.json", ocr_extractor=ocr_extractor
    )
    print(
        f"  CORD OCR cached: {len(cord_ocr)} receipts | "
        f"mean_conf={sum(d.quality.mean_ocr_confidence for d in cord_ocr) / len(cord_ocr):.4f}"
    )

    docvqa_docs, docvqa_examples = load_docvqa_ood_benchmark(
        Path("data/raw/docvqa/docvqa_test.parquet"),
        unanswerable_ratio=0.35,
        seed=42,
        include_images=True,
    )
    docvqa_out = Path("data/processed/docvqa_ood")
    _save_metadata_json(docvqa_out, "DocVQA val/test subset", docvqa_docs, docvqa_examples)
    docvqa_ocr = cache_external_ocr_results(
        docvqa_docs, docvqa_out / "test_ocr.json", ocr_extractor=ocr_extractor
    )
    print(
        f"  DocVQA OCR cached: {len(docvqa_ocr)} pages | "
        f"mean_conf={sum(d.quality.mean_ocr_confidence for d in docvqa_ocr) / len(docvqa_ocr):.4f}"
    )
    print(f"Done in {perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
