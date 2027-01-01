import argparse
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

from trustdoc.core import ALL_SIGNAL_COLUMNS, MultiSignalReliabilityEstimator
from trustdoc.datasets.funsd import FUNSDDataset
from trustdoc.datasets.funsd_entities import extract_oracle_word_sequence
from trustdoc.evaluation import (
    FUNSD_LABELS,
    compute_classification_metrics,
    compute_reliability_summary,
)
from trustdoc.models.transformers import (
    apply_lora_to_model,
    count_parameter_efficiency,
    encode_document_chunks,
    merge_all_lora_weights,
    predict_entity_probabilities,
    train_token_classifier,
)
from trustdoc.pipeline import TrustDocPipeline
from trustdoc.qa import anls_score
from trustdoc.schemas import QAExample, QAPrediction

CONFIG = Path("configs/experiments/efficiency_and_lora.yaml")


def select_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_peak_rss_mb() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / (1024.0 * 1024.0)


def fit_and_save_reliability_estimator(config: dict[str, Any], output_path: Path) -> None:
    """Fit MultiSignalReliabilityEstimator on RapidOCR validation QA signals and persist."""
    signals_df = pd.read_csv(config["dataset"]["rapidocr_signals_csv"])
    examples = [
        QAExample(**item)
        for item in json.loads(Path(config["dataset"]["qa_examples_json"]).read_text(encoding="utf-8"))
    ]
    # Re-load RapidOCR track decisions to derive exact ANLS correctness labels.
    dec_path = Path(config["dataset"]["rapidocr_signals_csv"]).parent / "decisions.json"
    decisions = json.loads(dec_path.read_text(encoding="utf-8"))
    preds_by_id = {d["example_id"]: d for d in decisions}

    raw_preds_map = json.loads(Path(config["dataset"]["qa_predictions_json"]).read_text(encoding="utf-8"))
    _ = raw_preds_map  # kept for completeness check

    # Use stored predicted_answer from decisions? Better: recompute from predictions if stored;
    # note decisions store "" on ABSTAIN, so use raw predictions if needed or store raw in decisions.
    # Actually let's compute correctness cleanly via TrustDocPipeline + LayoutLM-DocQA? Wait:
    # `decisions.json` has `example_id` and `raw_confidence`, while `FUNSD-RETRIEVAL-QA-001` has `oracle`.
    # Wait: let's inspect `anls_score` using `decisions.json`? No, decisions.json masked ABSTAIN!
    # Instead we pass `qa_model` in `TrustDocPipeline` or compute predictions once if needed.
    # Even simpler: compute correctness from `LayoutLMDocQABaseline` on RapidOCR cached lines!
    from trustdoc.qa import LayoutLMDocQABaseline
    from trustdoc.retrieval import build_ocr_regions
    from trustdoc.schemas import OCRDocumentResult, RetrievedRegion

    ocr_raw = json.loads(Path("data/processed/funsd_ocr/validation.json").read_text(encoding="utf-8"))
    ocr_docs = {item["document_id"]: OCRDocumentResult(**item) for item in ocr_raw}
    dataset = FUNSDDataset(Path(config["dataset"]["raw_path"]), split="train")
    docs_by_id = {doc.document_id: doc for doc in dataset}

    qa_model = LayoutLMDocQABaseline(device="cpu")
    labels = []
    for ex in examples:
        if not ex.is_answerable:
            labels.append(0)
            continue
        doc = docs_by_id[ex.document_id]
        regs = [
            RetrievedRegion(region=r, score=1.0, rank=i)
            for i, r in enumerate(build_ocr_regions(ocr_docs[ex.document_id]), start=1)
        ]
        pred: QAPrediction = qa_model.predict(ex, regs, doc.width, doc.height)
        labels.append(1 if anls_score(pred.predicted_answer, ex.answers) >= 0.5 else 0)

    _ = preds_by_id
    y = np.asarray(labels, dtype=np.int64)
    estimator = MultiSignalReliabilityEstimator(feature_columns=ALL_SIGNAL_COLUMNS, c=1.0)
    estimator.fit(signals_df, y)
    pipeline = TrustDocPipeline(reliability_estimator=estimator, tau_low=0.35, tau_high=0.65)
    pipeline.save_estimator(output_path)
    print(f"Saved fitted MultiSignalReliabilityEstimator to {output_path}")


def run_lora_benchmark(
    experiment_id: str,
    model_name: str,
    model: torch.nn.Module,
    target_modules: list[str],
    train_ids: list[str],
    val_ids: list[str],
    docs_by_id: dict[str, Any],
    oracle_seqs: dict[str, Any],
    tokenizer: Any,
    processor: Any | None,
    lcfg: dict[str, Any],
    epochs: int,
    device: torch.device,
) -> dict[str, Any]:
    replaced = apply_lora_to_model(
        model,
        target_modules=target_modules,
        rank=lcfg["rank"],
        alpha=lcfg["alpha"],
        dropout=lcfg["dropout"],
    )
    eff = count_parameter_efficiency(model)
    print(f"\n===== {experiment_id} (LoRA layers={replaced}, trainable={eff['trainable_percent']:.2f}%) =====")

    tr_chunks = []
    for idx, did in enumerate(train_ids):
        tr_chunks.extend(
            encode_document_chunks(
                idx,
                docs_by_id[did],
                oracle_seqs[did],
                tokenizer=tokenizer,
                processor=processor,
                use_image=False,
                max_length=lcfg["max_length"],
                max_subwords=lcfg["max_subwords"],
                context_overlap_words=lcfg["context_overlap_words"],
            )
        )
    va_seqs = [oracle_seqs[did] for did in val_ids]
    va_chunks = []
    for idx, did in enumerate(val_ids):
        va_chunks.extend(
            encode_document_chunks(
                idx,
                docs_by_id[did],
                oracle_seqs[did],
                tokenizer=tokenizer,
                processor=processor,
                use_image=False,
                max_length=lcfg["max_length"],
                max_subwords=lcfg["max_subwords"],
                context_overlap_words=lcfg["context_overlap_words"],
            )
        )

    history, best_ep, tr_time = train_token_classifier(
        model,
        tr_chunks,
        va_chunks,
        va_seqs,
        device=device,
        epochs=epochs,
        batch_size=lcfg["batch_size"],
        learning_rate=lcfg["learning_rate"],
        weight_decay=lcfg["weight_decay"],
        seed=lcfg["seed"],
    )

    t_unmerged = perf_counter()
    probs_unmerged, targets, _, _, _ = predict_entity_probabilities(
        model, va_chunks, va_seqs, device=device, batch_size=lcfg["batch_size"]
    )
    lat_unmerged = 1000.0 * (perf_counter() - t_unmerged) / len(val_ids)

    merged_layers = merge_all_lora_weights(model)
    t_merged = perf_counter()
    probs_merged, _, _, _, _ = predict_entity_probabilities(
        model, va_chunks, va_seqs, device=device, batch_size=lcfg["batch_size"]
    )
    lat_merged = 1000.0 * (perf_counter() - t_merged) / len(val_ids)

    max_merge_diff = float(np.max(np.abs(probs_unmerged - probs_merged)))
    cls_m, _, _ = compute_classification_metrics(targets, probs_merged, labels=FUNSD_LABELS)
    rel_m, _, _ = compute_reliability_summary(targets, probs_merged)

    return {
        "experiment_id": experiment_id,
        "model": model_name,
        "device": str(device),
        "lora_rank": lcfg["rank"],
        "lora_layers": replaced,
        "merged_layers": merged_layers,
        "max_merge_prob_diff": max_merge_diff,
        **eff,
        "best_epoch": best_ep,
        "train_runtime_seconds": tr_time,
        "unmerged_inf_ms_per_doc": lat_unmerged,
        "merged_inf_ms_per_doc": lat_merged,
        "accuracy": cls_m.accuracy,
        "macro_f1": cls_m.macro_f1,
        "ece_10_bins": rel_m.ece_10_bins,
        "aurc": rel_m.aurc,
        "peak_rss_mb": get_peak_rss_mb(),
        "epochs_logged": len(history),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LoRA efficiency and pipeline latency benchmarks.")
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    output_dir = Path(config["output"]["directory"])
    output_dir.mkdir(parents=True, exist_ok=True)

    splits = json.loads(Path(config["dataset"]["split_config"]).read_text(encoding="utf-8"))
    train_ids: list[str] = splits["train"]
    val_ids: list[str] = splits["validation"]
    dataset = FUNSDDataset(Path(config["dataset"]["raw_path"]), split="train")
    docs_by_id = {doc.document_id: doc for doc in dataset}
    oracle_seqs = {did: extract_oracle_word_sequence(docs_by_id[did]) for did in train_ids + val_ids}

    lcfg = config["lora"]
    device = select_device()

    # 1. DistilBERT LoRA on MPS/CPU
    dcfg = lcfg["distilbert"]
    d_tok = AutoTokenizer.from_pretrained(dcfg["model_name"])
    d_model = AutoModelForTokenClassification.from_pretrained(
        dcfg["model_name"], num_labels=len(FUNSD_LABELS)
    )
    distil_res = run_lora_benchmark(
        dcfg["experiment_id"],
        dcfg["model_name"],
        d_model,
        dcfg["target_modules"],
        train_ids,
        val_ids,
        docs_by_id,
        oracle_seqs,
        d_tok,
        None,
        lcfg,
        lcfg["epochs"],
        device,
    )

    # 2. LayoutLMv3 LoRA (blank image) on CPU
    vcfg = lcfg["layoutlmv3"]
    l_proc = LayoutLMv3Processor.from_pretrained(vcfg["model_name"], apply_ocr=False)
    v_model = LayoutLMv3ForTokenClassification.from_pretrained(
        vcfg["model_name"], num_labels=len(FUNSD_LABELS)
    )
    layout_res = run_lora_benchmark(
        vcfg["experiment_id"],
        vcfg["model_name"],
        v_model,
        vcfg["target_modules"],
        train_ids,
        val_ids,
        docs_by_id,
        oracle_seqs,
        l_proc.tokenizer,
        l_proc,
        lcfg,
        vcfg["epochs"],
        torch.device(vcfg["device"]),
    )

    # 3. Fit & Save Production MultiSignalReliabilityEstimator + Benchmark E2E Pipeline Latency
    est_path = Path(config["estimator_output"])
    fit_and_save_reliability_estimator(config, est_path)

    est, tau_low, tau_high = TrustDocPipeline.load_estimator(est_path)
    pipeline = TrustDocPipeline(
        reliability_estimator=est,
        tau_low=tau_low,
        tau_high=tau_high,
        device="cpu",
    )

    examples = [
        QAExample(**item)
        for item in json.loads(Path(config["dataset"]["qa_examples_json"]).read_text(encoding="utf-8"))
    ]
    ans_ex = next(ex for ex in examples if ex.is_answerable)
    unans_ex = next(ex for ex in examples if not ex.is_answerable)

    e2e_samples = []
    for label, ex in (("answerable", ans_ex), ("unanswerable", unans_ex)):
        resp = pipeline.run_on_image(
            docs_by_id[ex.document_id].image_path,
            ex.question,
            document_id=ex.document_id,
        )
        e2e_samples.append(
            {
                "case": label,
                "question": ex.question,
                "gold_answers": ex.answers,
                "decision": resp.decision_record.decision,
                "predicted_answer": resp.decision_record.predicted_answer,
                "reliability_score": resp.decision_record.reliability_score,
                "reasons": resp.decision_record.reasons,
                "stage_latencies_ms": resp.stage_latencies_ms,
            }
        )

    summary = {
        "experiment_id": config["experiment_id"],
        "lora_benchmarks": [distil_res, layout_res],
        "e2e_pipeline_samples": e2e_samples,
    }
    pd.DataFrame([distil_res, layout_res]).to_csv(output_dir / "lora_comparison.csv", index=False)
    (output_dir / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n===== LORA EFFICIENCY SUMMARY =====")
    print(pd.DataFrame([distil_res, layout_res]).to_string(index=False))
    print("\n===== END-TO-END PIPELINE PROFILING =====")
    print(json.dumps(e2e_samples, indent=2))


if __name__ == "__main__":
    main()
