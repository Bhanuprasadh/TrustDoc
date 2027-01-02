import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from trustdoc.datasets.funsd import FUNSDDataset
from trustdoc.qa import LayoutLMDocQABaseline, anls_score, build_funsd_qa_examples
from trustdoc.retrieval import build_ocr_regions, build_oracle_regions
from trustdoc.schemas import (
    DocumentRegion,
    OCRDocumentResult,
    QAExample,
    QAPrediction,
    RetrievedRegion,
)
from trustdoc.verification import (
    build_structured_verification_premise,
    build_verification_hypothesis,
    compute_answer_grounding_signals,
    compute_question_grounding_signals,
    train_lora_nli_verifier,
)

DEFAULT_CONFIG = Path("configs/experiments/multigenre_lora_and_shift_conformal.yaml")


def _load_external_train_split(
    split_dir: Path,
) -> tuple[
    list[QAExample],
    dict[str, list[DocumentRegion]],
    dict[str, list[DocumentRegion]],
    dict[str, tuple[int, int]],
]:
    examples = [
        QAExample(**row)
        for row in json.loads((split_dir / "qa_examples.json").read_text(encoding="utf-8"))
    ]
    oracle_raw = json.loads((split_dir / "oracle_regions.json").read_text(encoding="utf-8"))
    ocr_raw = json.loads((split_dir / "ocr.json").read_text(encoding="utf-8"))

    ora_regions: dict[str, list[DocumentRegion]] = {}
    doc_dims: dict[str, tuple[int, int]] = {}
    for item in oracle_raw:
        did = item["document_id"]
        doc_dims[did] = (int(item["width"]), int(item["height"]))
        ora_regions[did] = [DocumentRegion(**r) for r in item["oracle_regions"]]

    ocr_regions: dict[str, list[DocumentRegion]] = {}
    for item in ocr_raw:
        ocr_doc = OCRDocumentResult(**item)
        ocr_regions[ocr_doc.document_id] = build_ocr_regions(ocr_doc)

    return examples, ora_regions, ocr_regions, doc_dims


def _predict_or_load_fullpage(
    examples: list[QAExample],
    regions_by_doc: dict[str, list[DocumentRegion]],
    doc_dims: dict[str, tuple[int, int]],
    cache_path: Path,
    qa_model: LayoutLMDocQABaseline,
) -> list[QAPrediction]:
    if cache_path.is_file():
        return [
            QAPrediction(**row)
            for row in json.loads(cache_path.read_text(encoding="utf-8"))
        ]
    preds: list[QAPrediction] = []
    for ex in examples:
        w, h = doc_dims[ex.document_id]
        ranked = [
            RetrievedRegion(region=r, score=1.0, rank=idx)
            for idx, r in enumerate(regions_by_doc[ex.document_id], start=1)
        ]
        preds.append(qa_model.predict(ex, ranked, w, h))
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(
        json.dumps([p.model_dump(mode="json") for p in preds], indent=2),
        encoding="utf-8",
    )
    return preds


def _build_pairs(
    examples: list[QAExample],
    predictions: list[QAPrediction],
    regions_by_doc: dict[str, list[DocumentRegion]],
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


def _split_and_cap_genre(
    pairs: list[tuple[str, str]],
    labels: list[int],
    doc_ids: list[str],
    dev_fraction: float,
    max_pairs: int,
    seed: int,
) -> tuple[list[tuple[str, str]], list[int], list[tuple[str, str]], list[int]]:
    rng = np.random.default_rng(seed)
    unique_docs = sorted(set(doc_ids))
    rng.shuffle(unique_docs)
    n_dev = max(6, round(len(unique_docs) * dev_fraction))
    dev_docs = set(unique_docs[:n_dev])

    tr_idx = [i for i, d in enumerate(doc_ids) if d not in dev_docs]
    dv_idx = [i for i, d in enumerate(doc_ids) if d in dev_docs]

    max_tr = round(max_pairs * (1.0 - dev_fraction))
    max_dv = max(1, max_pairs - max_tr)
    if len(tr_idx) > max_tr:
        tr_idx = sorted(rng.choice(tr_idx, size=max_tr, replace=False).tolist())
    if len(dv_idx) > max_dv:
        dv_idx = sorted(rng.choice(dv_idx, size=max_dv, replace=False).tolist())

    return (
        [pairs[i] for i in tr_idx],
        [labels[i] for i in tr_idx],
        [pairs[i] for i in dv_idx],
        [labels[i] for i in dv_idx],
    )


def main(config_path: Path = DEFAULT_CONFIG) -> None:
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    lora_cfg: dict[str, Any] = cfg["lora_nli"]
    funsd_cfg: dict[str, Any] = cfg["funsd"]
    mg_cfg: dict[str, Any] = cfg["multigenre_train"]
    seed = int(cfg["seed"])
    anls_thr = float(cfg["calibration"]["anls_correct_threshold"])
    dev_frac = float(lora_cfg["dev_doc_fraction"])
    max_per_genre = int(mg_cfg["max_pairs_per_genre"])

    # 1. FUNSD train docs (strictly train partition)
    splits = json.loads(Path(funsd_cfg["split_config"]).read_text(encoding="utf-8"))
    train_ids = list(splits["train"])
    train_ds = FUNSDDataset(Path(funsd_cfg["raw_path"]), split="train")
    all_funsd = {d.document_id: d for d in [train_ds[i] for i in range(len(train_ds))]}
    funsd_train_docs = [all_funsd[did] for did in train_ids]
    funsd_ocr_raw = json.loads(
        (Path(funsd_cfg["ocr_cache_path"]) / "train.json").read_text(encoding="utf-8")
    )
    funsd_ocr_map = {item["document_id"]: OCRDocumentResult(**item) for item in funsd_ocr_raw}
    funsd_ex = build_funsd_qa_examples(
        funsd_train_docs,
        unanswerable_ratio=float(mg_cfg["unanswerable_ratio"]),
        seed=seed,
        max_answerable_per_doc=12,
    )
    funsd_cache = Path(lora_cfg["funsd_train_cache_dir"])
    funsd_ocr_preds = [
        QAPrediction(**row)
        for row in json.loads((funsd_cache / "train_ocr_qa_predictions.json").read_text(encoding="utf-8"))
    ]
    funsd_ora_preds = [
        QAPrediction(**row)
        for row in json.loads((funsd_cache / "train_oracle_qa_predictions.json").read_text(encoding="utf-8"))
    ]
    funsd_ocr_reg = {d.document_id: build_ocr_regions(funsd_ocr_map[d.document_id]) for d in funsd_train_docs}
    funsd_ora_reg = {d.document_id: build_oracle_regions(d) for d in funsd_train_docs}

    fp1, fy1, fd1 = _build_pairs(funsd_ex, funsd_ocr_preds, funsd_ocr_reg, anls_thr)
    fp2, fy2, fd2 = _build_pairs(funsd_ex, funsd_ora_preds, funsd_ora_reg, anls_thr)
    ftr_p, ftr_y, fdv_p, fdv_y = _split_and_cap_genre(
        fp1 + fp2, fy1 + fy2, fd1 + fd2, dev_frac, max_per_genre, seed
    )

    # 2. CORD validation & DocVQA train splits (zero test overlap)
    qa_model = LayoutLMDocQABaseline(model_name=cfg["qa_model"]["layoutlm_model_name"], device="cpu")
    mg_cache = Path(lora_cfg["multigenre_cache_dir"])
    mg_cache.mkdir(parents=True, exist_ok=True)

    cord_ex, cord_ora_reg, cord_ocr_reg, cord_dims = _load_external_train_split(
        Path(mg_cfg["cord_out_dir"])
    )
    cord_ocr_preds = _predict_or_load_fullpage(
        cord_ex, cord_ocr_reg, cord_dims, mg_cache / "cord_mg_ocr_preds.json", qa_model
    )
    cord_ora_preds = _predict_or_load_fullpage(
        cord_ex, cord_ora_reg, cord_dims, mg_cache / "cord_mg_ora_preds.json", qa_model
    )
    cp1, cy1, cd1 = _build_pairs(cord_ex, cord_ocr_preds, cord_ocr_reg, anls_thr)
    cp2, cy2, cd2 = _build_pairs(cord_ex, cord_ora_preds, cord_ora_reg, anls_thr)
    ctr_p, ctr_y, cdv_p, cdv_y = _split_and_cap_genre(
        cp1 + cp2, cy1 + cy2, cd1 + cd2, dev_frac, max_per_genre, seed + 1
    )

    doc_ex, doc_ora_reg, doc_ocr_reg, doc_dims = _load_external_train_split(
        Path(mg_cfg["docvqa_out_dir"])
    )
    doc_ocr_preds = _predict_or_load_fullpage(
        doc_ex, doc_ocr_reg, doc_dims, mg_cache / "docvqa_mg_ocr_preds.json", qa_model
    )
    doc_ora_preds = _predict_or_load_fullpage(
        doc_ex, doc_ora_reg, doc_dims, mg_cache / "docvqa_mg_ora_preds.json", qa_model
    )
    dp1, dy1, dd1 = _build_pairs(doc_ex, doc_ocr_preds, doc_ocr_reg, anls_thr)
    dp2, dy2, dd2 = _build_pairs(doc_ex, doc_ora_preds, doc_ora_reg, anls_thr)
    dtr_p, dtr_y, ddv_p, ddv_y = _split_and_cap_genre(
        dp1 + dp2, dy1 + dy2, dd1 + dd2, dev_frac, max_per_genre, seed + 2
    )

    train_pairs = ftr_p + ctr_p + dtr_p
    train_labels = ftr_y + ctr_y + dtr_y
    dev_pairs = fdv_p + cdv_p + ddv_p
    dev_labels = fdv_y + cdv_y + ddv_y

    print(
        f"Training Multi-Genre LoRA-NLI: FUNSD=({len(ftr_p)}/{len(fdv_p)}), "
        f"CORD=({len(ctr_p)}/{len(cdv_p)}), DocVQA=({len(dtr_p)}/{len(ddv_p)}) -> "
        f"total train={len(train_pairs)} (pos={sum(train_labels)}), "
        f"dev={len(dev_pairs)} (pos={sum(dev_labels)})"
    )

    summary = train_lora_nli_verifier(
        train_pairs=train_pairs,
        train_labels=train_labels,
        val_pairs=dev_pairs,
        val_labels=dev_labels,
        output_dir=Path(lora_cfg["multigenre_checkpoint_dir"]),
        model_name=str(lora_cfg["base_model_name"]),
        rank=int(lora_cfg["rank"]),
        alpha=float(lora_cfg["alpha"]),
        lr=float(lora_cfg["lr"]),
        weight_decay=float(lora_cfg["weight_decay"]),
        epochs=3,
        batch_size=int(lora_cfg["batch_size"]),
        max_length=int(lora_cfg["max_length"]),
        seed=seed,
        device="cpu",
    )
    out = {
        "train_pairs_by_genre": {"funsd": len(ftr_p), "cord": len(ctr_p), "docvqa": len(dtr_p)},
        "dev_pairs_by_genre": {"funsd": len(fdv_p), "cord": len(cdv_p), "docvqa": len(ddv_p)},
        "total_parameters": summary.total_parameters,
        "trainable_parameters": summary.trainable_parameters,
        "trainable_percent": summary.trainable_percent,
        "best_internal_dev_auroc": summary.best_val_auroc,
        "best_internal_dev_loss": summary.best_val_loss,
        "train_runtime_seconds": summary.train_runtime_seconds,
        "checkpoint_dir": summary.checkpoint_dir,
    }
    (mg_cache / "multigenre_lora_nli_train_summary.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train multi-genre structure-aware LoRA-NLI verifier")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    main(args.config)
