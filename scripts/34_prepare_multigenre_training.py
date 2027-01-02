import json
from pathlib import Path
from time import perf_counter

import pandas as pd
import yaml

from trustdoc.datasets.external_ood import (
    cache_external_ocr_results,
    load_cord_ood_benchmark,
    load_docvqa_ood_benchmark,
)
from trustdoc.ocr.engine import RapidOCRExtractor

DEFAULT_CONFIG = Path("configs/experiments/multigenre_lora_and_shift_conformal.yaml")


def _save_split(out_dir: Path, name: str, docs, examples) -> None:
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
    print(f"[{name}] docs={len(docs)} | qa={len(examples)} (ans={n_ans}, unans={len(examples)-n_ans})")


def main(config_path: Path = DEFAULT_CONFIG) -> None:
    t0 = perf_counter()
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    mg = cfg["multigenre_train"]
    seed = int(cfg["seed"])
    unans_ratio = float(mg["unanswerable_ratio"])

    ocr_extractor = RapidOCRExtractor()

    cord_docs, cord_examples = load_cord_ood_benchmark(
        Path(mg["cord_val_parquet"]),
        unanswerable_ratio=unans_ratio,
        seed=seed,
        include_images=True,
        max_docs=int(mg["cord_max_docs"]),
        id_prefix="cord_mg_",
    )
    cord_out = Path(mg["cord_out_dir"])
    _save_split(cord_out, "CORD Validation (Multi-Genre Train)", cord_docs, cord_examples)
    cord_ocr_path = cord_out / "ocr.json"
    if not cord_ocr_path.is_file():
        cache_external_ocr_results(cord_docs, cord_ocr_path, ocr_extractor=ocr_extractor)

    docvqa_test_df = pd.read_parquet(Path(mg["docvqa_test_parquet"]), columns=["id"])
    exclude_raw_ids = {str(v).strip() for v in docvqa_test_df["id"].tolist() if str(v).strip()}

    docvqa_docs, docvqa_examples = load_docvqa_ood_benchmark(
        Path(mg["docvqa_train_parquet"]),
        unanswerable_ratio=unans_ratio,
        seed=seed,
        include_images=True,
        max_docs=int(mg["docvqa_max_docs"]),
        id_prefix="docvqa_mg_",
        exclude_raw_ids=exclude_raw_ids,
    )
    docvqa_out = Path(mg["docvqa_out_dir"])
    _save_split(docvqa_out, "DocVQA Train Subset (Zero-Test-Overlap)", docvqa_docs, docvqa_examples)
    docvqa_ocr_path = docvqa_out / "ocr.json"
    if not docvqa_ocr_path.is_file():
        cache_external_ocr_results(docvqa_docs, docvqa_ocr_path, ocr_extractor=ocr_extractor)

    print(f"Prepared multi-genre training splits in {perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
