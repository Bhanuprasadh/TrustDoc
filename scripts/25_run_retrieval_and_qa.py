import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import yaml

from trustdoc.datasets.funsd import FUNSDDataset
from trustdoc.qa import (
    ExtractiveQABaseline,
    LayoutLMDocQABaseline,
    build_funsd_qa_examples,
    evaluate_qa_predictions,
    evaluate_retrieval,
)
from trustdoc.retrieval import (
    BM25Retriever,
    DenseMiniLMRetriever,
    TFIDFRetriever,
    build_ocr_regions,
    build_oracle_regions,
    expand_with_spatial_neighbors,
    format_evidence_context,
)
from trustdoc.schemas import (
    DocumentRegion,
    OCRDocumentResult,
    QAExample,
    QAPrediction,
    RetrievedRegion,
)

CONFIG = Path("configs/experiments/funsd_retrieval_and_qa.yaml")


def select_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def run_retrievers(
    examples: list[QAExample],
    regions_by_doc: dict[str, list[DocumentRegion]],
    dense_encoder: DenseMiniLMRetriever,
    rcfg: dict[str, Any],
) -> tuple[dict[str, dict[str, list[RetrievedRegion]]], list[dict[str, Any]]]:
    """Run lexical, dense, and spatial-hybrid retrievers over document regions."""
    top_k = rcfg["top_k"]
    bm25_index = {did: BM25Retriever(regs) for did, regs in regions_by_doc.items()}
    tfidf_index = {did: TFIDFRetriever(regs) for did, regs in regions_by_doc.items()}
    dense_embs = {
        did: dense_encoder.encode_texts([r.text for r in regs])
        for did, regs in regions_by_doc.items()
    }

    methods: dict[str, dict[str, list[RetrievedRegion]]] = {
        "bm25": {},
        "tfidf_char": {},
        "dense_minilm": {},
        "bm25_spatial": {},
        "dense_spatial": {},
    }

    for ex in examples:
        did = ex.document_id
        regs = regions_by_doc[did]

        r_bm25 = bm25_index[did].retrieve(ex.question, top_k=top_k)
        r_tfidf = tfidf_index[did].retrieve(ex.question, top_k=top_k)
        r_dense = dense_encoder.retrieve_from_embeddings(
            ex.question, regs, dense_embs[did], top_k=top_k
        )

        methods["bm25"][ex.example_id] = r_bm25
        methods["tfidf_char"][ex.example_id] = r_tfidf
        methods["dense_minilm"][ex.example_id] = r_dense
        methods["bm25_spatial"][ex.example_id] = expand_with_spatial_neighbors(
            r_bm25[:2],
            regs,
            max_total=top_k,
            neighbors_per_seed=rcfg["neighbors_per_seed"],
            max_distance_px=rcfg["max_distance_px"],
        )
        methods["dense_spatial"][ex.example_id] = expand_with_spatial_neighbors(
            r_dense[:2],
            regs,
            max_total=top_k,
            neighbors_per_seed=rcfg["neighbors_per_seed"],
            max_distance_px=rcfg["max_distance_px"],
        )

    rows: list[dict[str, Any]] = []
    for name, results_map in methods.items():
        metrics = evaluate_retrieval(
            examples,
            results_map,
            k_values=(1, 3, 5),
            iou_threshold=rcfg["iou_threshold"],
        )
        rows.append({"retriever": name, **metrics})

    return methods, rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FUNSD Evidence Retrieval and QA Baselines.")
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    output_dir = Path(config["output"]["directory"])
    output_dir.mkdir(parents=True, exist_ok=True)

    splits = json.loads(Path(config["dataset"]["split_config"]).read_text(encoding="utf-8"))
    val_ids: list[str] = splits["validation"]

    dataset = FUNSDDataset(Path(config["dataset"]["raw_path"]), split="train")
    docs_by_id = {doc.document_id: doc for doc in dataset}
    val_docs = [docs_by_id[did] for did in val_ids]

    examples = build_funsd_qa_examples(
        val_docs,
        unanswerable_ratio=config["dataset"]["unanswerable_ratio"],
        seed=config["dataset"]["seed"],
    )
    ans_count = sum(1 for ex in examples if ex.is_answerable)
    unans_count = len(examples) - ans_count
    print(f"Built FUNSD Validation QA Set: {len(examples)} queries ({ans_count} answerable, {unans_count} unanswerable)")

    # Save QA dataset snapshot for Phase 8-9 verification & calibration reuse.
    (output_dir / "funsd_val_qa_examples.json").write_text(
        json.dumps([ex.model_dump() for ex in examples], indent=2),
        encoding="utf-8",
    )

    oracle_regions = {did: build_oracle_regions(docs_by_id[did]) for did in val_ids}
    ocr_raw = json.loads(
        (Path(config["dataset"]["ocr_cache_path"]) / "validation.json").read_text(encoding="utf-8")
    )
    ocr_docs = {item["document_id"]: OCRDocumentResult(**item) for item in ocr_raw}
    ocr_regions = {did: build_ocr_regions(ocr_docs[did]) for did in val_ids}

    device = select_device()
    rcfg = config["retrieval"]
    dense_encoder = DenseMiniLMRetriever(
        model_name=rcfg["dense_model_name"],
        device=device,
    )

    oracle_ret_map, oracle_ret_rows = run_retrievers(examples, oracle_regions, dense_encoder, rcfg)
    ocr_ret_map, ocr_ret_rows = run_retrievers(examples, ocr_regions, dense_encoder, rcfg)

    retrieval_rows = [
        {"source": "oracle", **row} for row in oracle_ret_rows
    ] + [
        {"source": "rapidocr", **row} for row in ocr_ret_rows
    ]
    ret_df = pd.DataFrame(retrieval_rows)
    ret_df.to_csv(output_dir / "retrieval_comparison.csv", index=False)
    print("\n===== EVIDENCE RETRIEVAL COMPARISON =====")
    print(ret_df.to_string(index=False))

    # QA Baselines over top-K retrieved evidence (best hybrid retriever: dense_spatial + bm25_spatial)
    qcfg = config["qa_models"]
    roberta_qa = ExtractiveQABaseline(
        model_name=qcfg["extractive_text"]["model_name"],
        device=device,
        max_length=qcfg["extractive_text"]["max_length"],
    )
    layoutlm_qa = LayoutLMDocQABaseline(
        model_name=qcfg["layout_docqa"]["model_name"],
        device=device,
        max_length=qcfg["layout_docqa"]["max_length"],
    )

    qa_runs: list[tuple[str, str, str, dict[str, list[RetrievedRegion]]]] = [
        ("roberta_squad2", "oracle", "bm25_spatial", oracle_ret_map),
        ("roberta_squad2", "oracle", "dense_spatial", oracle_ret_map),
        ("roberta_squad2", "rapidocr", "dense_spatial", ocr_ret_map),
        ("layoutlm_docqa", "oracle", "dense_spatial", oracle_ret_map),
        ("layoutlm_docqa", "rapidocr", "dense_spatial", ocr_ret_map),
        ("layoutlm_docqa", "oracle", "full_page_oracle", {
            ex.example_id: [
                RetrievedRegion(region=r, score=1.0, rank=idx)
                for idx, r in enumerate(oracle_regions[ex.document_id], start=1)
            ]
            for ex in examples
        }),
    ]

    qa_summary_rows: list[dict[str, Any]] = []
    saved_predictions: dict[str, list[dict[str, Any]]] = {}

    for model_key, source_name, ret_name, ret_dict in qa_runs:
        preds: list[QAPrediction] = []
        for ex in examples:
            retrieved = ret_dict[ret_name][ex.example_id] if ret_name in ret_dict else ret_dict[ex.example_id]
            doc = docs_by_id[ex.document_id]
            if model_key == "roberta_squad2":
                ctx = format_evidence_context(retrieved)
                pred = roberta_qa.predict(ex, retrieved, ctx)
            else:
                pred = layoutlm_qa.predict(
                    ex,
                    retrieved,
                    image_width=doc.width,
                    image_height=doc.height,
                )
            preds.append(pred)

        raw_metrics = evaluate_qa_predictions(examples, preds, confidence_threshold=None)
        thresh_metrics = evaluate_qa_predictions(examples, preds, confidence_threshold=0.5)
        row = {
            "qa_model": model_key,
            "source": source_name,
            "retriever": ret_name,
            **raw_metrics,
            "anls_at_conf_0.5": thresh_metrics["answerable_anls"],
            "unsupported_at_conf_0.5": thresh_metrics["unsupported_answer_rate"],
        }
        qa_summary_rows.append(row)
        run_tag = f"{model_key}__{source_name}__{ret_name}"
        saved_predictions[run_tag] = [p.model_dump() for p in preds]

    qa_df = pd.DataFrame(qa_summary_rows)
    qa_df.to_csv(output_dir / "qa_comparison.csv", index=False)
    (output_dir / "qa_predictions.json").write_text(
        json.dumps(saved_predictions, indent=2),
        encoding="utf-8",
    )
    (output_dir / "results.json").write_text(
        json.dumps(
            {
                "experiment_id": config["experiment_id"],
                "device": str(device),
                "answerable_examples": ans_count,
                "unanswerable_examples": unans_count,
                "retrieval": retrieval_rows,
                "qa": qa_summary_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n===== DOCUMENT QA COMPARISON =====")
    print(qa_df.to_string(index=False))


if __name__ == "__main__":
    main()
