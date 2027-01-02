import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from trustdoc.datasets.funsd import FUNSDDataset
from trustdoc.qa import LayoutLMDocQABaseline, anls_score, build_funsd_qa_examples
from trustdoc.retrieval import build_ocr_regions, build_oracle_regions
from trustdoc.schemas import OCRDocumentResult, QAPrediction, RetrievedRegion
from trustdoc.verification import (
    build_structured_verification_premise,
    build_verification_hypothesis,
    compute_answer_grounding_signals,
    compute_question_grounding_signals,
    train_lora_nli_verifier,
)

DEFAULT_CONFIG = Path("configs/experiments/deep_uncertainty_conformal_and_ood.yaml")


def _build_pairs_from_predictions(
    examples,
    predictions: list[QAPrediction],
    regions_by_doc: dict[str, list],
    anls_threshold: float,
) -> tuple[list[tuple[str, str]], list[int], list[str]]:
    preds_by_id = {p.example_id: p for p in predictions}
    pairs: list[tuple[str, str]] = []
    labels: list[int] = []
    doc_ids: list[str] = []

    for ex in examples:
        pred = preds_by_id[ex.example_id]
        if not pred.predicted_answer.strip():
            continue
        regions = regions_by_doc[ex.document_id]
        _, _, anchor_reg = compute_question_grounding_signals(ex.question_text_raw, regions)
        _, _, _, ans_reg = compute_answer_grounding_signals(
            pred.predicted_answer, anchor_reg, regions
        )
        premise = build_structured_verification_premise(anchor_reg, ans_reg, regions)
        hypothesis = build_verification_hypothesis(ex.question, pred.predicted_answer)
        is_valid = int(
            ex.is_answerable and anls_score(pred.predicted_answer, ex.answers) >= anls_threshold
        )
        pairs.append((premise, hypothesis))
        labels.append(is_valid)
        doc_ids.append(ex.document_id)

    return pairs, labels, doc_ids


def main(config_path: Path = DEFAULT_CONFIG) -> None:
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    lora_cfg: dict[str, Any] = cfg["lora_nli"]
    funsd_cfg: dict[str, Any] = cfg["funsd"]
    seed = int(cfg["seed"])

    splits = json.loads(Path(funsd_cfg["split_config"]).read_text(encoding="utf-8"))
    train_ids = list(splits["train"])
    train_ds = FUNSDDataset(Path(funsd_cfg["raw_path"]), split="train")
    all_docs = {d.document_id: d for d in [train_ds[i] for i in range(len(train_ds))]}
    train_docs = [all_docs[doc_id] for doc_id in train_ids]

    ocr_raw = json.loads(
        (Path(funsd_cfg["ocr_cache_path"]) / "train.json").read_text(encoding="utf-8")
    )
    ocr_by_id = {item["document_id"]: OCRDocumentResult(**item) for item in ocr_raw}

    examples = build_funsd_qa_examples(
        train_docs,
        unanswerable_ratio=float(lora_cfg["unanswerable_ratio"]),
        seed=seed,
        max_answerable_per_doc=int(lora_cfg["max_answerable_per_doc"]),
    )

    cache_dir = Path(lora_cfg["train_cache_dir"])
    cache_dir.mkdir(parents=True, exist_ok=True)
    ocr_pred_cache = cache_dir / "train_ocr_qa_predictions.json"
    ora_pred_cache = cache_dir / "train_oracle_qa_predictions.json"

    ocr_regions_by_doc = {
        doc.document_id: build_ocr_regions(ocr_by_id[doc.document_id]) for doc in train_docs
    }
    ora_regions_by_doc = {
        doc.document_id: build_oracle_regions(doc) for doc in train_docs
    }
    doc_dims = {doc.document_id: (doc.width, doc.height) for doc in train_docs}

    if ocr_pred_cache.is_file() and ora_pred_cache.is_file():
        ocr_preds = [
            QAPrediction(**row)
            for row in json.loads(ocr_pred_cache.read_text(encoding="utf-8"))
        ]
        ora_preds = [
            QAPrediction(**row)
            for row in json.loads(ora_pred_cache.read_text(encoding="utf-8"))
        ]
    else:
        qa_model = LayoutLMDocQABaseline(model_name=cfg["qa_model"]["layoutlm_model_name"], device="cpu")
        ocr_preds = []
        ora_preds = []
        for ex in examples:
            w, h = doc_dims[ex.document_id]
            ocr_ret = [
                RetrievedRegion(region=r, score=1.0, rank=idx)
                for idx, r in enumerate(ocr_regions_by_doc[ex.document_id], start=1)
            ]
            ora_ret = [
                RetrievedRegion(region=r, score=1.0, rank=idx)
                for idx, r in enumerate(ora_regions_by_doc[ex.document_id], start=1)
            ]
            ocr_preds.append(qa_model.predict(ex, ocr_ret, w, h))
            ora_preds.append(qa_model.predict(ex, ora_ret, w, h))

        ocr_pred_cache.write_text(
            json.dumps([p.model_dump(mode="json") for p in ocr_preds], indent=2),
            encoding="utf-8",
        )
        ora_pred_cache.write_text(
            json.dumps([p.model_dump(mode="json") for p in ora_preds], indent=2),
            encoding="utf-8",
        )

    anls_thr = float(cfg["calibration"]["anls_correct_threshold"])
    p_ocr, y_ocr, d_ocr = _build_pairs_from_predictions(
        examples, ocr_preds, ocr_regions_by_doc, anls_threshold=anls_thr
    )
    p_ora, y_ora, d_ora = _build_pairs_from_predictions(
        examples, ora_preds, ora_regions_by_doc, anls_threshold=anls_thr
    )

    all_pairs = p_ocr + p_ora
    all_labels = y_ocr + y_ora
    all_doc_ids = d_ocr + d_ora

    # Strict document-disjoint train/dev split WITHIN the 119 training docs only
    rng = np.random.default_rng(seed)
    shuffled_docs = list(train_ids)
    rng.shuffle(shuffled_docs)
    n_dev = max(8, round(len(shuffled_docs) * float(lora_cfg["dev_doc_fraction"])))
    dev_set = set(shuffled_docs[:n_dev])

    train_pairs = [p for p, d in zip(all_pairs, all_doc_ids, strict=True) if d not in dev_set]
    train_labels = [y for y, d in zip(all_labels, all_doc_ids, strict=True) if d not in dev_set]
    dev_pairs = [p for p, d in zip(all_pairs, all_doc_ids, strict=True) if d in dev_set]
    dev_labels = [y for y, d in zip(all_labels, all_doc_ids, strict=True) if d in dev_set]

    print(
        f"Training LoRA-NLI strictly on 119 FUNSD train docs "
        f"(train_pairs={len(train_pairs)} pos={sum(train_labels)}, "
        f"internal_dev_pairs={len(dev_pairs)} pos={sum(dev_labels)}; "
        f"val/test/CORD/DocVQA untouched)"
    )

    summary = train_lora_nli_verifier(
        train_pairs=train_pairs,
        train_labels=train_labels,
        val_pairs=dev_pairs,
        val_labels=dev_labels,
        output_dir=Path(lora_cfg["checkpoint_dir"]),
        model_name=str(lora_cfg["base_model_name"]),
        rank=int(lora_cfg["rank"]),
        alpha=float(lora_cfg["alpha"]),
        lr=float(lora_cfg["lr"]),
        weight_decay=float(lora_cfg["weight_decay"]),
        epochs=int(lora_cfg["epochs"]),
        batch_size=int(lora_cfg["batch_size"]),
        max_length=int(lora_cfg["max_length"]),
        seed=seed,
        device="cpu",
    )

    out_summary = {
        "train_docs_total": len(train_ids),
        "internal_dev_docs": len(dev_set),
        "train_pairs": len(train_pairs),
        "dev_pairs": len(dev_pairs),
        "total_parameters": summary.total_parameters,
        "trainable_parameters": summary.trainable_parameters,
        "trainable_percent": summary.trainable_percent,
        "best_internal_dev_auroc": summary.best_val_auroc,
        "best_internal_dev_loss": summary.best_val_loss,
        "train_runtime_seconds": summary.train_runtime_seconds,
        "checkpoint_dir": summary.checkpoint_dir,
    }
    (cache_dir / "lora_nli_train_summary.json").write_text(
        json.dumps(out_summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(out_summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train structure-aware LoRA-NLI verifier")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    main(args.config)
