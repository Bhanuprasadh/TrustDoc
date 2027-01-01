import argparse
import gc
import json
import resource
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    LayoutLMv3ForTokenClassification,
    LayoutLMv3Processor,
)

from trustdoc.datasets.funsd import FUNSDDataset
from trustdoc.datasets.funsd_entities import (
    EntityWordSequence,
    extract_ocr_word_sequence,
    extract_oracle_word_sequence,
)
from trustdoc.evaluation import (
    FUNSD_LABELS,
    aggregate_seed_metrics,
    build_prediction_frame,
    compute_classification_metrics,
    compute_reliability_summary,
    save_classification_artifacts,
    save_reliability_artifacts,
)
from trustdoc.models.torch_nn.mlp import TorchMLP
from trustdoc.models.torch_nn.trainer import train as train_mlp
from trustdoc.models.transformers import (
    encode_document_chunks,
    predict_entity_probabilities,
    train_token_classifier,
)
from trustdoc.schemas.document import OCRDocumentResult

CONFIG = Path("configs/experiments/funsd_modality_ablations.yaml")


def select_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def release_memory(device: torch.device) -> None:
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()


def get_peak_rss_mb() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / (1024.0 * 1024.0)


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_full_experiment(
    output_dir: Path,
    experiment_id: str,
    model_name: str,
    y_val: np.ndarray,
    probabilities: np.ndarray,
    doc_ids: list[str],
    entity_ids: list[int],
    parameters: int,
    train_runtime_seconds: float,
    inference_seconds: float,
    num_val_docs: int,
    extra_results: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cls_metrics, report, matrix = compute_classification_metrics(
        y_val,
        probabilities,
        labels=FUNSD_LABELS,
        parameters=parameters,
    )
    predictions = build_prediction_frame(
        y_val,
        probabilities,
        labels=FUNSD_LABELS,
        document_ids=doc_ids,
        entity_ids=entity_ids,
    )
    save_classification_artifacts(
        output_dir,
        cls_metrics,
        report,
        matrix,
        predictions,
        FUNSD_LABELS,
        confusion_title=f"{experiment_id} — Validation Confusion Matrix",
    )

    rel_metrics, bins, rc = compute_reliability_summary(y_val, probabilities)
    save_reliability_artifacts(output_dir, rel_metrics, bins, rc, generate_plots=True)

    summary = {
        "experiment_id": experiment_id,
        "model": model_name,
        "parameters": parameters,
        "validation_samples": len(y_val),
        "validation_documents": num_val_docs,
        "train_runtime_seconds": train_runtime_seconds,
        "inference_runtime_seconds": inference_seconds,
        "inference_ms_per_doc": 1000.0 * inference_seconds / max(num_val_docs, 1),
        "peak_rss_mb": get_peak_rss_mb(),
        "classification": cls_metrics.model_dump(),
        "reliability": rel_metrics.model_dump(),
        **(extra_results or {}),
    }
    (output_dir / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_spatial_mlp_ablation(
    config: dict[str, Any],
    output_root: Path,
    skip_existing: bool = False,
) -> dict[str, Any]:
    cfg = config["spatial_mlp"]
    exp_id = cfg["experiment_id"]
    exp_dir = output_root / exp_id
    results_file = exp_dir / "results.json"
    if skip_existing and results_file.is_file():
        print(f"Skipping completed {exp_id}")
        return json.loads(results_file.read_text(encoding="utf-8"))

    exp_dir.mkdir(parents=True, exist_ok=True)
    proc_root = Path(config["dataset"]["processed_path"])
    with (
        np.load(proc_root / "train_scaled.npz") as train_npz,
        np.load(proc_root / "validation_scaled.npz") as val_npz,
    ):
        k = cfg["feature_count"]
        x_train = train_npz["X"][:, :k]
        y_train = train_npz["y"]
        x_val = val_npz["X"][:, :k]
        y_val = val_npz["y"]
        val_doc_ids = [str(x) for x in val_npz["document_ids"]]
        val_ent_ids = [int(x) for x in val_npz["entity_ids"]]

    xt = torch.from_numpy(x_train).float()
    yt = torch.from_numpy(y_train).long()
    xv = torch.from_numpy(x_val).float()
    yv = torch.from_numpy(y_val).long()

    seed_records: list[dict[str, float]] = []
    seed42_probs: np.ndarray | None = None
    seed42_runtime = 0.0
    params = 0

    for seed in cfg["seeds"]:
        torch.manual_seed(seed)
        model = TorchMLP(
            input_dim=k,
            hidden_dim1=cfg["hidden_dim1"],
            hidden_dim2=cfg["hidden_dim2"],
            output_dim=cfg["output_dim"],
            seed=seed,
        )
        params = model.count_parameters()
        optimizer = torch.optim.SGD(model.parameters(), lr=cfg["learning_rate"])

        t0 = perf_counter()
        train_mlp(
            model,
            optimizer,
            xt,
            yt,
            xv,
            yv,
            epochs=cfg["epochs"],
            batch_size=cfg["batch_size"],
            seed=seed,
            verbose=False,
        )
        runtime = perf_counter() - t0
        probs = model.predict_proba(xv).numpy()

        cls_m, _, _ = compute_classification_metrics(y_val, probs, labels=FUNSD_LABELS)
        rel_m, _, _ = compute_reliability_summary(y_val, probs)
        seed_records.append(
            {
                "accuracy": cls_m.accuracy,
                "macro_f1": cls_m.macro_f1,
                "ece_10_bins": rel_m.ece_10_bins,
                "multiclass_brier_score": rel_m.multiclass_brier_score,
                "nll": rel_m.nll,
                "aurc": rel_m.aurc,
                "high_confidence_errors": float(rel_m.high_confidence_errors),
                "runtime_seconds": runtime,
            }
        )
        if seed == 42:
            seed42_probs = probs
            seed42_runtime = runtime

    aggregates = {key: val.model_dump() for key, val in aggregate_seed_metrics(seed_records).items()}
    assert seed42_probs is not None
    t_inf0 = perf_counter()
    _ = seed42_probs.argmax(axis=1)
    t_inf = perf_counter() - t_inf0

    summary = save_full_experiment(
        exp_dir,
        exp_id,
        "TorchMLP (8 spatial features)",
        y_val,
        seed42_probs,
        val_doc_ids,
        val_ent_ids,
        parameters=params,
        train_runtime_seconds=seed42_runtime,
        inference_seconds=t_inf,
        num_val_docs=30,
        extra_results={"multiseed": aggregates, "seeds": cfg["seeds"]},
    )
    print(
        f"[{exp_id}] 5-seed Macro F1: {aggregates['macro_f1']['mean']:.4f} ± {aggregates['macro_f1']['std']:.4f} | "
        f"AURC: {aggregates['aurc']['mean']:.4f} ± {aggregates['aurc']['std']:.4f}"
    )
    return summary


def encode_split(
    doc_ids: list[str],
    docs_by_id: dict[str, Any],
    sequences_by_id: dict[str, EntityWordSequence],
    tokenizer: Any,
    processor: Any | None,
    use_image: bool,
    tcfg: dict[str, Any],
) -> tuple[list[EntityWordSequence], list[Any]]:
    sequences: list[EntityWordSequence] = []
    chunks: list[Any] = []
    for doc_idx, doc_id in enumerate(doc_ids):
        seq = sequences_by_id[doc_id]
        sequences.append(seq)
        chunks.extend(
            encode_document_chunks(
                doc_idx,
                docs_by_id[doc_id],
                seq,
                tokenizer=tokenizer,
                processor=processor,
                use_image=use_image,
                max_length=tcfg["max_length"],
                max_subwords=tcfg["max_subwords"],
                context_overlap_words=tcfg["context_overlap_words"],
            )
        )
    return sequences, chunks


def run_transformer_experiment(
    experiment_id: str,
    model_label: str,
    model: torch.nn.Module,
    train_ids: list[str],
    val_ids: list[str],
    docs_by_id: dict[str, Any],
    oracle_seqs: dict[str, EntityWordSequence],
    tokenizer: Any,
    processor: Any | None,
    use_image: bool,
    tcfg: dict[str, Any],
    device: torch.device,
    output_root: Path,
    save_checkpoint: bool = False,
) -> tuple[dict[str, Any], float]:
    print(f"\n===== {experiment_id} =====")
    _, tr_chunks = encode_split(train_ids, docs_by_id, oracle_seqs, tokenizer, processor, use_image, tcfg)
    va_seqs, va_chunks = encode_split(val_ids, docs_by_id, oracle_seqs, tokenizer, processor, use_image, tcfg)

    history, best_ep, tr_time = train_token_classifier(
        model,
        tr_chunks,
        va_chunks,
        va_seqs,
        device=device,
        epochs=tcfg["epochs"],
        batch_size=tcfg["batch_size"],
        gradient_accumulation_steps=tcfg.get("gradient_accumulation_steps", 1),
        learning_rate=tcfg["learning_rate"],
        weight_decay=tcfg["weight_decay"],
        seed=tcfg["seed"],
    )

    t_inf0 = perf_counter()
    probs, targets, _, pred_doc_ids, pred_ent_ids = predict_entity_probabilities(
        model, va_chunks, va_seqs, device=device, batch_size=tcfg["batch_size"]
    )
    t_inf = perf_counter() - t_inf0

    exp_dir = output_root / experiment_id
    exp_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(exp_dir / "history.csv", index=False)
    if save_checkpoint:
        torch.save(model.state_dict(), exp_dir / "best_model.pt")

    summary = save_full_experiment(
        exp_dir,
        experiment_id,
        model_label,
        targets,
        probs,
        pred_doc_ids,
        pred_ent_ids,
        parameters=count_parameters(model),
        train_runtime_seconds=tr_time,
        inference_seconds=t_inf,
        num_val_docs=len(val_ids),
        extra_results={"best_epoch": best_ep, "device": str(device)},
    )
    return summary, tr_time


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FUNSD H1 modality ablations.")
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    output_root = Path(config["output"]["directory"])
    splits = json.loads(Path(config["dataset"]["split_config"]).read_text(encoding="utf-8"))
    train_ids: list[str] = splits["train"]
    val_ids: list[str] = splits["validation"]

    dataset = FUNSDDataset(Path(config["dataset"]["raw_path"]), split="train")
    docs_by_id = {doc.document_id: doc for doc in dataset}

    oracle_seqs = {
        doc_id: extract_oracle_word_sequence(docs_by_id[doc_id])
        for doc_id in train_ids + val_ids
    }

    ocr_cache = Path(config["dataset"]["ocr_cache_path"]) / "validation.json"
    ocr_raw = json.loads(ocr_cache.read_text(encoding="utf-8"))
    ocr_docs = {item["document_id"]: OCRDocumentResult(**item) for item in ocr_raw}
    ocr_val_seqs = {
        doc_id: extract_ocr_word_sequence(docs_by_id[doc_id], ocr_docs[doc_id])
        for doc_id in val_ids
    }

    device = select_device()
    print(f"Running modality ablations on device: {device}")

    all_summaries: list[dict[str, Any]] = []
    all_summaries.append(
        run_spatial_mlp_ablation(config, output_root, skip_existing=args.skip_existing)
    )

    tcfg = config["transformers"]

    # 1. Text-only DistilBERT
    text_cfg = tcfg["text_only"]
    text_results = output_root / text_cfg["experiment_id"] / "results.json"
    if args.skip_existing and text_results.is_file():
        print(f"Skipping completed {text_cfg['experiment_id']}")
        all_summaries.append(json.loads(text_results.read_text(encoding="utf-8")))
    else:
        text_tok = AutoTokenizer.from_pretrained(text_cfg["model_name"])
        text_model = AutoModelForTokenClassification.from_pretrained(
            text_cfg["model_name"], num_labels=len(FUNSD_LABELS)
        )
        text_summary, _ = run_transformer_experiment(
            text_cfg["experiment_id"],
            text_cfg["model_name"],
            text_model,
            train_ids,
            val_ids,
            docs_by_id,
            oracle_seqs,
            text_tok,
            None,
            False,
            tcfg,
            device,
            output_root,
        )
        all_summaries.append(text_summary)
        del text_model
        release_memory(device)

    # 2. LayoutLMv3 (Text + 2D Layout, Blank Image)
    layout_device = torch.device(tcfg.get("layout_device", str(device)))
    noimg_cfg = tcfg["layout_no_image"]
    l_proc = LayoutLMv3Processor.from_pretrained(noimg_cfg["model_name"], apply_ocr=False)
    l_tok = l_proc.tokenizer

    noimg_results = output_root / noimg_cfg["experiment_id"] / "results.json"
    if args.skip_existing and noimg_results.is_file():
        print(f"Skipping completed {noimg_cfg['experiment_id']}")
        all_summaries.append(json.loads(noimg_results.read_text(encoding="utf-8")))
    else:
        noimg_model = LayoutLMv3ForTokenClassification.from_pretrained(
            noimg_cfg["model_name"], num_labels=len(FUNSD_LABELS)
        )
        noimg_summary, _ = run_transformer_experiment(
            noimg_cfg["experiment_id"],
            f"{noimg_cfg['model_name']} (blank image)",
            noimg_model,
            train_ids,
            val_ids,
            docs_by_id,
            oracle_seqs,
            l_tok,
            l_proc,
            False,
            tcfg,
            layout_device,
            output_root,
        )
        all_summaries.append(noimg_summary)
        del noimg_model
        release_memory(layout_device)

    # 3. LayoutLMv3 Multimodal (Real Image + Oracle Words/Boxes) + OCR Eval
    mm_cfg = tcfg["layout_multimodal"]
    mm_model = LayoutLMv3ForTokenClassification.from_pretrained(
        mm_cfg["model_name"], num_labels=len(FUNSD_LABELS)
    )
    mm_results = output_root / mm_cfg["experiment_id"] / "results.json"
    mm_ckpt = output_root / mm_cfg["experiment_id"] / "best_model.pt"
    if args.skip_existing and mm_results.is_file() and mm_ckpt.is_file():
        print(f"Loading completed {mm_cfg['experiment_id']} for OCR eval")
        mm_summary = json.loads(mm_results.read_text(encoding="utf-8"))
        tr_time_mm = float(mm_summary["train_runtime_seconds"])
        mm_model.load_state_dict(torch.load(mm_ckpt, map_location=layout_device))
        mm_model = mm_model.to(layout_device)
    else:
        mm_summary, tr_time_mm = run_transformer_experiment(
            mm_cfg["experiment_id"],
            f"{mm_cfg['model_name']} (multimodal oracle)",
            mm_model,
            train_ids,
            val_ids,
            docs_by_id,
            oracle_seqs,
            l_tok,
            l_proc,
            True,
            tcfg,
            layout_device,
            output_root,
            save_checkpoint=True,
        )
    all_summaries.append(mm_summary)

    # 4. Evaluate Multimodal LayoutLMv3 on Cached RapidOCR Inputs
    va_seqs_ocr, va_chunks_ocr = encode_split(
        val_ids, docs_by_id, ocr_val_seqs, l_tok, l_proc, True, tcfg
    )
    t_inf0 = perf_counter()
    probs_ocr, targets_ocr, _, doc_ids_ocr, ent_ids_ocr = predict_entity_probabilities(
        mm_model, va_chunks_ocr, va_seqs_ocr, device=layout_device, batch_size=tcfg["batch_size"]
    )
    t_inf_ocr = perf_counter() - t_inf0
    all_summaries.append(
        save_full_experiment(
            output_root / mm_cfg["ocr_eval_experiment_id"],
            mm_cfg["ocr_eval_experiment_id"],
            f"{mm_cfg['model_name']} (multimodal + RapidOCR)",
            targets_ocr,
            probs_ocr,
            doc_ids_ocr,
            ent_ids_ocr,
            parameters=count_parameters(mm_model),
            train_runtime_seconds=tr_time_mm,
            inference_seconds=t_inf_ocr,
            num_val_docs=len(val_ids),
            extra_results={"evaluated_from": mm_cfg["experiment_id"], "device": str(layout_device)},
        )
    )
    del mm_model
    release_memory(layout_device)

    comp_rows = [
        {
            "experiment_id": item["experiment_id"],
            "model": item["model"],
            "parameters": item["parameters"],
            "accuracy": item["classification"]["accuracy"],
            "macro_f1": item["classification"]["macro_f1"],
            "ece_10_bins": item["reliability"]["ece_10_bins"],
            "brier": item["reliability"]["multiclass_brier_score"],
            "aurc": item["reliability"]["aurc"],
            "high_conf_errors": item["reliability"]["high_confidence_errors"],
            "train_runtime_s": item["train_runtime_seconds"],
            "inf_ms_per_doc": item["inference_ms_per_doc"],
        }
        for item in all_summaries
    ]
    comp_df = pd.DataFrame(comp_rows)
    ablation_dir = output_root / "FUNSD-MODALITY-ABLATIONS"
    ablation_dir.mkdir(parents=True, exist_ok=True)
    comp_df.to_csv(ablation_dir / "comparison.csv", index=False)
    print("\n===== MODALITY ABLATION COMPARISON =====")
    print(comp_df.to_string(index=False))


if __name__ == "__main__":
    main()
