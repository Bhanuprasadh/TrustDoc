import argparse
import gc
import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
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

from trustdoc.core import (
    ALL_SIGNAL_COLUMNS,
    SIGNAL_GROUPS,
    MultiSignalReliabilityEstimator,
    TemperatureScaler,
    apply_selective_policy,
    evaluate_qa_reliability,
    explain_signals,
    probabilities_to_logits,
)
from trustdoc.datasets.funsd import FUNSDDataset
from trustdoc.datasets.funsd_entities import (
    extract_ocr_word_sequence,
    extract_oracle_word_sequence,
)
from trustdoc.evaluation import (
    FUNSD_LABELS,
    build_prediction_frame,
    compute_classification_metrics,
    compute_reliability_summary,
    save_classification_artifacts,
    save_reliability_artifacts,
)
from trustdoc.features.entity_features import extract_entity_features
from trustdoc.models.torch_nn.mlp import TorchMLP
from trustdoc.models.transformers import (
    encode_document_chunks,
    predict_entity_probabilities,
    train_token_classifier,
)
from trustdoc.ocr import RapidOCRExtractor, evaluate_ocr_against_funsd
from trustdoc.pipeline import TrustDocPipeline
from trustdoc.preprocessing import compute_image_quality
from trustdoc.qa import (
    ExtractiveQABaseline,
    LayoutLMDocQABaseline,
    anls_score,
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
    DocumentQualityMetrics,
    DocumentRegion,
    OCRDocumentResult,
    QAExample,
    QAPrediction,
    RetrievedRegion,
    TrustDecisionRecord,
    VerificationSignals,
)
from trustdoc.verification import NLIVerifier, extract_verification_signals_batch

CONFIG = Path("configs/experiments/funsd_final_test.yaml")
LABEL_TO_ID = {label: idx for idx, label in enumerate(FUNSD_LABELS)}


def select_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def release_memory(device: torch.device) -> None:
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()


def fit_temp_scaler_from_csv(val_preds_csv: Path) -> TemperatureScaler:
    df = pd.read_csv(val_preds_csv)
    probs = df[[f"probability_{lbl}" for lbl in FUNSD_LABELS]].to_numpy(dtype=np.float64)
    targets = pd.Categorical(df["actual_class"], categories=list(FUNSD_LABELS)).codes
    logits = probabilities_to_logits(probs)
    return TemperatureScaler().fit(logits, targets)


def save_entity_test_eval(
    output_dir: Path,
    model_key: str,
    model_label: str,
    y_true: np.ndarray,
    probabilities: np.ndarray,
    doc_ids: list[str],
    entity_ids: list[int],
    parameters: int,
    temperature_scaler: TemperatureScaler | None = None,
) -> dict[str, Any]:
    sub_dir = output_dir / "entity" / model_key
    sub_dir.mkdir(parents=True, exist_ok=True)

    cls_m, report, matrix = compute_classification_metrics(
        y_true, probabilities, labels=FUNSD_LABELS, parameters=parameters
    )
    preds = build_prediction_frame(
        y_true,
        probabilities,
        labels=FUNSD_LABELS,
        document_ids=doc_ids,
        entity_ids=entity_ids,
    )
    save_classification_artifacts(
        sub_dir,
        cls_m,
        report,
        matrix,
        preds,
        FUNSD_LABELS,
        confusion_title=f"FUNSD Test — {model_label}",
        generate_plots=True,
    )
    raw_rel, bins, rc = compute_reliability_summary(y_true, probabilities)
    save_reliability_artifacts(sub_dir, raw_rel, bins, rc, generate_plots=True)

    row: dict[str, Any] = {
        "model_key": model_key,
        "model": model_label,
        "parameters": parameters,
        "test_entities": len(y_true),
        "accuracy": cls_m.accuracy,
        "macro_f1": cls_m.macro_f1,
        "weighted_f1": cls_m.weighted_f1,
        "raw_ece_10_bins": raw_rel.ece_10_bins,
        "raw_brier": raw_rel.multiclass_brier_score,
        "raw_nll": raw_rel.nll,
        "raw_aurc": raw_rel.aurc,
        "raw_high_conf_errors": raw_rel.high_confidence_errors,
    }

    if temperature_scaler is not None:
        scaled_probs = temperature_scaler.predict_proba(probabilities_to_logits(probabilities))
        cal_rel, _, _ = compute_reliability_summary(y_true, scaled_probs)
        row["val_temperature"] = temperature_scaler.temperature
        row["temp_scaled_ece_10_bins"] = cal_rel.ece_10_bins
        row["temp_scaled_brier"] = cal_rel.multiclass_brier_score
        row["temp_scaled_nll"] = cal_rel.nll
        row["temp_scaled_aurc"] = cal_rel.aurc
        row["temp_scaled_high_conf_errors"] = cal_rel.high_confidence_errors

    return row


def run_test_ocr(
    cfg: dict[str, Any],
    test_docs: list[Any],
    output_dir: Path,
) -> tuple[dict[str, OCRDocumentResult], dict[str, Any], pd.DataFrame]:
    cache_path = Path(cfg["dataset"]["ocr_cache_path"]) / "test.json"
    eval_csv_path = output_dir / "per_document_ocr_eval_test.csv"
    summary_path = output_dir / "ocr_test_summary.json"

    extractor = RapidOCRExtractor(
        low_conf_threshold=cfg["ocr"]["low_conf_threshold"],
        y_tolerance=cfg["ocr"]["y_tolerance"],
    )

    if cache_path.is_file() and eval_csv_path.is_file() and summary_path.is_file():
        print("Loaded cached held-out test OCR results.")
        ocr_raw = json.loads(cache_path.read_text(encoding="utf-8"))
        ocr_docs = {item["document_id"]: OCRDocumentResult(**item) for item in ocr_raw}
        eval_df = pd.read_csv(eval_csv_path)
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        return ocr_docs, summary, eval_df

    ocr_docs: dict[str, OCRDocumentResult] = {}
    cached_payload: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []

    for doc in test_docs:
        ocr_doc = extractor.extract(doc.image_path, document_id=doc.document_id)
        eval_row = evaluate_ocr_against_funsd(
            ocr_doc,
            doc,
            iou_threshold=cfg["ocr"]["iou_threshold"],
            ocr_cover_threshold=cfg["ocr"]["ocr_cover_threshold"],
        )
        rows.append(
            {
                "document_id": doc.document_id,
                **eval_row,
                "low_conf_ratio": ocr_doc.quality.low_conf_ratio,
                "contrast_std": ocr_doc.quality.contrast_std,
                "foreground_ratio": ocr_doc.quality.foreground_ratio,
            }
        )
        ocr_docs[doc.document_id] = ocr_doc
        cached_payload.append(ocr_doc.model_dump())

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cached_payload, indent=2), encoding="utf-8")

    eval_df = pd.DataFrame(rows)
    eval_df.to_csv(eval_csv_path, index=False)

    summary = {
        "documents": len(eval_df),
        "total_non_empty_entities": int(eval_df["non_empty_entities"].sum()),
        "total_matched_entities": int(eval_df["matched_entities"].sum()),
        "mean_entity_detection_recall": float(eval_df["entity_detection_recall"].mean()),
        "mean_entity_text_similarity": float(eval_df["mean_text_similarity"].mean()),
        "mean_entity_exact_match": float(eval_df["exact_match_rate"].mean()),
        "mean_best_iou": float(eval_df["mean_best_iou"].mean()),
        "mean_document_text_similarity": float(eval_df["document_text_similarity"].mean()),
        "mean_ocr_confidence": float(eval_df["mean_ocr_confidence"].mean()),
        "mean_low_conf_ratio": float(eval_df["low_conf_ratio"].mean()),
        "mean_laplacian_variance": float(eval_df["laplacian_variance"].mean()),
        "total_runtime_seconds": float(eval_df["runtime_seconds"].sum()),
        "mean_runtime_per_page_seconds": float(eval_df["runtime_seconds"].mean()),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return ocr_docs, summary, eval_df


def run_test_entity_classification(
    cfg: dict[str, Any],
    train_val_docs: dict[str, Any],
    train_ids: list[str],
    val_ids: list[str],
    test_docs: list[Any],
    ocr_test_docs: dict[str, OCRDocumentResult],
    device: torch.device,
    output_dir: Path,
) -> list[dict[str, Any]]:
    ecfg = cfg["entity_models"]
    proc_root = Path(cfg["dataset"]["processed_path"])

    # 1. Extract & standardize 20 tabular features using train-only scaler
    with np.load(proc_root / "scaler.npz") as scaler_npz:
        feat_mean = scaler_npz["mean"]
        feat_scale = scaler_npz["scale"]

    feats: list[np.ndarray] = []
    labels: list[int] = []
    tab_doc_ids: list[str] = []
    tab_ent_ids: list[int] = []
    for doc in test_docs:
        for ent in doc.entities:
            feats.append(extract_entity_features(ent, doc.width, doc.height))
            labels.append(LABEL_TO_ID[ent["label"]])
            tab_doc_ids.append(doc.document_id)
            tab_ent_ids.append(int(ent["id"]))

    x_test = np.asarray(feats, dtype=np.float32)
    y_test = np.asarray(labels, dtype=np.int64)
    x_test_scaled = ((x_test - feat_mean) / feat_scale).astype(np.float32)

    rows: list[dict[str, Any]] = []

    # Logistic Regression
    logreg = joblib.load(ecfg["logreg_checkpoint"])
    rows.append(
        save_entity_test_eval(
            output_dir,
            "logreg",
            "LogisticRegression (20 features)",
            y_test,
            logreg.predict_proba(x_test_scaled),
            tab_doc_ids,
            tab_ent_ids,
            parameters=int(logreg.coef_.size + logreg.intercept_.size),
        )
    )

    # Random Forest
    rf = joblib.load(ecfg["rf_checkpoint"])
    rows.append(
        save_entity_test_eval(
            output_dir,
            "random_forest",
            "RandomForest (20 features)",
            y_test,
            rf.predict_proba(x_test_scaled),
            tab_doc_ids,
            tab_ent_ids,
            parameters=0,
        )
    )

    # Torch MLP + validation Temperature Scaling
    mlp = TorchMLP(input_dim=20, hidden_dim1=64, hidden_dim2=32, output_dim=4, seed=42)
    mlp.load_state_dict(torch.load(ecfg["torch_mlp_checkpoint"], map_location="cpu"))
    mlp_probs = mlp.predict_proba(torch.from_numpy(x_test_scaled).float()).numpy()
    mlp_scaler = fit_temp_scaler_from_csv(Path(ecfg["torch_mlp_val_preds"]))
    rows.append(
        save_entity_test_eval(
            output_dir,
            "torch_mlp",
            "TorchMLP (20-64-32-4)",
            y_test,
            mlp_probs,
            tab_doc_ids,
            tab_ent_ids,
            parameters=mlp.count_parameters(),
            temperature_scaler=mlp_scaler,
        )
    )

    # Build word sequences for Transformer models
    test_oracle_seqs = [extract_oracle_word_sequence(doc) for doc in test_docs]
    test_ocr_seqs = [
        extract_ocr_word_sequence(doc, ocr_test_docs[doc.document_id]) for doc in test_docs
    ]

    # DistilBERT (Text-Only): train on train_ids with val_ids early stopping
    d_tok = AutoTokenizer.from_pretrained(ecfg["distilbert_model_name"])
    d_model = AutoModelForTokenClassification.from_pretrained(
        ecfg["distilbert_model_name"], num_labels=len(FUNSD_LABELS)
    )
    train_seqs = [extract_oracle_word_sequence(train_val_docs[did]) for did in train_ids]
    val_seqs = [extract_oracle_word_sequence(train_val_docs[did]) for did in val_ids]
    tr_chunks = [
        c
        for idx, did in enumerate(train_ids)
        for c in encode_document_chunks(
            idx,
            train_val_docs[did],
            train_seqs[idx],
            tokenizer=d_tok,
            processor=None,
            use_image=False,
            max_length=ecfg["max_length"],
            max_subwords=ecfg["max_subwords"],
            context_overlap_words=ecfg["context_overlap_words"],
        )
    ]
    va_chunks = [
        c
        for idx, did in enumerate(val_ids)
        for c in encode_document_chunks(
            idx,
            train_val_docs[did],
            val_seqs[idx],
            tokenizer=d_tok,
            processor=None,
            use_image=False,
            max_length=ecfg["max_length"],
            max_subwords=ecfg["max_subwords"],
            context_overlap_words=ecfg["context_overlap_words"],
        )
    ]
    print("\nTraining DistilBERT (train-only, val early stopping) for held-out test eval...")
    train_token_classifier(
        d_model,
        tr_chunks,
        va_chunks,
        val_seqs,
        device=device,
        epochs=ecfg["epochs"],
        batch_size=ecfg["batch_size"],
        learning_rate=ecfg["learning_rate"],
        weight_decay=ecfg["weight_decay"],
        seed=ecfg["seed"],
        verbose=True,
    )
    d_val_probs, d_val_targets, _, _, _ = predict_entity_probabilities(
        d_model, va_chunks, val_seqs, device=device, batch_size=ecfg["batch_size"]
    )
    d_scaler = TemperatureScaler().fit(probabilities_to_logits(d_val_probs), d_val_targets)

    d_te_chunks = [
        c
        for idx, doc in enumerate(test_docs)
        for c in encode_document_chunks(
            idx,
            doc,
            test_oracle_seqs[idx],
            tokenizer=d_tok,
            processor=None,
            use_image=False,
            max_length=ecfg["max_length"],
            max_subwords=ecfg["max_subwords"],
            context_overlap_words=ecfg["context_overlap_words"],
        )
    ]
    d_te_probs, d_te_targets, _, d_doc_ids, d_ent_ids = predict_entity_probabilities(
        d_model, d_te_chunks, test_oracle_seqs, device=device, batch_size=ecfg["batch_size"]
    )
    d_params = sum(p.numel() for p in d_model.parameters() if p.requires_grad)
    rows.append(
        save_entity_test_eval(
            output_dir,
            "distilbert_oracle",
            "DistilBERT (Text-Only Oracle)",
            d_te_targets,
            d_te_probs,
            d_doc_ids,
            d_ent_ids,
            parameters=d_params,
            temperature_scaler=d_scaler,
        )
    )
    del d_model
    release_memory(device)

    # LayoutLMv3 Multimodal (loaded frozen from FUNSD-LAYOUTLMV3-ORACLE-001/best_model.pt)
    l_proc = LayoutLMv3Processor.from_pretrained(ecfg["layoutlmv3_model_name"], apply_ocr=False)
    l_model = LayoutLMv3ForTokenClassification.from_pretrained(
        ecfg["layoutlmv3_model_name"], num_labels=len(FUNSD_LABELS)
    )
    l_model.load_state_dict(torch.load(ecfg["layoutlmv3_checkpoint"], map_location="cpu"))
    l_model.eval()
    l_params = sum(p.numel() for p in l_model.parameters())
    l_scaler = fit_temp_scaler_from_csv(Path(ecfg["layoutlmv3_val_preds"]))

    for tag, seqs, label in (
        ("layoutlmv3_oracle", test_oracle_seqs, "LayoutLMv3 (Multimodal Oracle)"),
        ("layoutlmv3_rapidocr", test_ocr_seqs, "LayoutLMv3 (Multimodal + RapidOCR)"),
    ):
        chunks = [
            c
            for idx, doc in enumerate(test_docs)
            for c in encode_document_chunks(
                idx,
                doc,
                seqs[idx],
                tokenizer=l_proc.tokenizer,
                processor=l_proc,
                use_image=True,
                max_length=ecfg["max_length"],
                max_subwords=ecfg["max_subwords"],
                context_overlap_words=ecfg["context_overlap_words"],
            )
        ]
        probs, targets, _, pred_dids, pred_eids = predict_entity_probabilities(
            l_model, chunks, seqs, device=torch.device("cpu"), batch_size=ecfg["batch_size"]
        )
        rows.append(
            save_entity_test_eval(
                output_dir,
                tag,
                label,
                targets,
                probs,
                pred_dids,
                pred_eids,
                parameters=l_params,
                temperature_scaler=l_scaler,
            )
        )

    del l_model
    release_memory(torch.device("cpu"))
    return rows


def run_test_retrieval(
    examples: list[QAExample],
    regions_by_doc: dict[str, list[DocumentRegion]],
    dense_encoder: DenseMiniLMRetriever,
    rcfg: dict[str, Any],
) -> tuple[dict[str, dict[str, list[RetrievedRegion]]], list[dict[str, Any]]]:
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


def build_val_correctness(
    val_examples: list[QAExample],
    preds_by_id: dict[str, str],
    anls_threshold: float,
) -> np.ndarray:
    return np.asarray(
        [
            1
            if (ex.is_answerable and anls_score(preds_by_id[ex.example_id], ex.answers) >= anls_threshold)
            else 0
            for ex in val_examples
        ],
        dtype=np.int64,
    )


def evaluate_frozen_reliability_track(
    track_name: str,
    test_examples: list[QAExample],
    test_predictions: list[QAPrediction],
    test_signals_df: pd.DataFrame,
    test_signals_objs: list[VerificationSignals],
    val_signals_df: pd.DataFrame,
    val_correctness: np.ndarray,
    cfg: dict[str, Any],
    output_dir: Path,
    frozen_trustdoc_estimator: MultiSignalReliabilityEstimator | None = None,
) -> tuple[pd.DataFrame, dict[str, Any], list[TrustDecisionRecord]]:
    vcfg = cfg["verification_and_calibration"]
    preds_by_id = {p.example_id: p for p in test_predictions}
    target_covs = tuple(vcfg["target_coverages"])

    test_correctness = np.asarray(
        [
            1
            if (
                ex.is_answerable
                and anls_score(preds_by_id[ex.example_id].predicted_answer, ex.answers)
                >= vcfg["anls_correct_threshold"]
            )
            else 0
            for ex in test_examples
        ],
        dtype=np.int64,
    )

    # Fit baselines strictly on validation data (zero test leakage)
    val_raw = np.clip(val_signals_df["raw_confidence"].to_numpy(dtype=np.float64), 1e-6, 1.0 - 1e-6)
    val_logits = probabilities_to_logits(np.column_stack([1.0 - val_raw, val_raw]))
    temp_scaler = TemperatureScaler().fit(val_logits, val_correctness)

    test_raw = test_signals_df["raw_confidence"].to_numpy(dtype=np.float64)
    test_raw_clipped = np.clip(test_raw, 1e-6, 1.0 - 1e-6)
    test_logits = probabilities_to_logits(np.column_stack([1.0 - test_raw_clipped, test_raw_clipped]))
    test_temp_scaled = temp_scaler.predict_proba(test_logits)[:, 1]

    cal_only_est = MultiSignalReliabilityEstimator(
        feature_columns=SIGNAL_GROUPS["base_uncertainty"], c=vcfg["logistic_c"]
    ).fit(val_signals_df, val_correctness)

    verif_cols = (
        SIGNAL_GROUPS["evidence_relevance"]
        + SIGNAL_GROUPS["spatial_grounding"]
        + SIGNAL_GROUPS["nli_consistency"]
    )
    verif_only_est = MultiSignalReliabilityEstimator(
        feature_columns=verif_cols, c=vcfg["logistic_c"]
    ).fit(val_signals_df, val_correctness)

    if frozen_trustdoc_estimator is None:
        trustdoc_est = MultiSignalReliabilityEstimator(
            feature_columns=ALL_SIGNAL_COLUMNS, c=vcfg["logistic_c"]
        ).fit(val_signals_df, val_correctness)
    else:
        trustdoc_est = frozen_trustdoc_estimator

    methods: dict[str, np.ndarray] = {
        "1_base_confidence": test_raw,
        "2_temperature_scaling": test_temp_scaled,
        "3_confidence_calibrator_only": cal_only_est.predict_proba(test_signals_df),
        "4_verification_signals_only": verif_only_est.predict_proba(test_signals_df),
        "5_trustdoc_multi_signal": np.clip(trustdoc_est.predict_proba(test_signals_df), 0.0, 1.0),
    }

    rows: list[dict[str, Any]] = []
    for method_name, scores in methods.items():
        m = evaluate_qa_reliability(
            test_examples,
            test_predictions,
            scores,
            test_correctness,
            target_coverages=target_covs,
        )
        rows.append({"track": track_name, "method": method_name, **m})

    trustdoc_scores = methods["5_trustdoc_multi_signal"]
    decisions: list[TrustDecisionRecord] = []
    for idx, ex in enumerate(test_examples):
        pred = preds_by_id[ex.example_id]
        sig = test_signals_objs[idx]
        dec = apply_selective_policy(
            float(trustdoc_scores[idx]),
            has_answer=bool(pred.predicted_answer.strip()),
            tau_low=vcfg["policy_tau_low"],
            tau_high=vcfg["policy_tau_high"],
        )
        decisions.append(
            TrustDecisionRecord(
                example_id=ex.example_id,
                document_id=ex.document_id,
                predicted_answer=pred.predicted_answer,
                raw_confidence=pred.confidence,
                reliability_score=float(trustdoc_scores[idx]),
                decision=dec,
                signals=sig,
                reasons=explain_signals(sig),
            )
        )

    policy_stats: dict[str, dict[str, float | int]] = {}
    for outcome in ("ANSWER", "REVIEW", "ABSTAIN"):
        idxs = [i for i, d in enumerate(decisions) if d.decision == outcome]
        if not idxs:
            policy_stats[outcome] = {"count": 0}
            continue
        sub_corr = test_correctness[idxs]
        unans_cnt = sum(1 for i in idxs if not test_examples[i].is_answerable)
        policy_stats[outcome] = {
            "count": len(idxs),
            "fraction": len(idxs) / len(test_examples),
            "valid_answer_precision": float(np.mean(sub_corr)),
            "unanswerable_fraction_in_bucket": unans_cnt / len(idxs),
        }

    track_dir = output_dir / track_name
    track_dir.mkdir(parents=True, exist_ok=True)
    comp_df = pd.DataFrame(rows)
    comp_df.to_csv(track_dir / "reliability_test_comparison.csv", index=False)
    test_signals_df.to_csv(track_dir / "verification_signals_test.csv", index=False)
    (track_dir / "decisions_test.json").write_text(
        json.dumps([d.model_dump() for d in decisions], indent=2),
        encoding="utf-8",
    )

    fig, ax = plt.subplots(figsize=(7, 5))
    for label, sc in (
        ("Base Confidence", test_raw),
        ("Confidence Calibrator", methods["3_confidence_calibrator_only"]),
        ("TrustDoc Multi-Signal", trustdoc_scores),
    ):
        order = np.argsort(-sc, kind="mergesort")
        covs = np.arange(1, len(test_correctness) + 1) / len(test_correctness)
        risks = np.cumsum(1.0 - test_correctness[order]) / np.arange(1, len(test_correctness) + 1)
        ax.plot(covs, risks, label=label)
    ax.set_xlabel("Coverage")
    ax.set_ylabel("Selective Risk (1 - Valid Answer Rate)")
    ax.set_title(f"Held-Out FUNSD Test Risk-Coverage ({track_name})")
    ax.set_xlim(0.05, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(track_dir / "test_qa_risk_coverage.png", dpi=300)
    plt.close(fig)

    return comp_df, {
        "val_temperature": temp_scaler.temperature,
        "policy_3way": policy_stats,
        "test_base_valid_rate": float(np.mean(test_correctness)),
    }, decisions


def build_error_analysis_summary(
    output_dir: Path,
    ocr_eval_df: pd.DataFrame,
    test_examples: list[QAExample],
    ocr_decisions: list[TrustDecisionRecord],
) -> dict[str, Any]:
    """Extract real quantitative & case-level failure records from held-out test outputs."""
    # 1. Entity error summary on LayoutLMv3 Oracle vs RapidOCR
    entity_summary: dict[str, Any] = {}
    for key in ("layoutlmv3_oracle", "layoutlmv3_rapidocr", "distilbert_oracle"):
        err_csv = output_dir / "entity" / key / "validation_errors.csv"
        cm_csv = output_dir / "entity" / key / "confusion_matrix.csv"
        if not err_csv.is_file() or not cm_csv.is_file():
            continue
        edf = pd.read_csv(err_csv)
        high_conf = edf.loc[edf["confidence"] >= 0.8].sort_values("confidence", ascending=False)
        pairs = (
            edf.groupby(["actual_class", "predicted_class"])
            .size()
            .reset_index(name="count")
            .sort_values("count", ascending=False)
        )
        entity_summary[key] = {
            "total_errors": len(edf),
            "high_conf_errors_ge_0_8": len(high_conf),
            "top_confusion_pairs": pairs.head(6).to_dict(orient="records"),
            "top_high_conf_samples": high_conf.head(5).to_dict(orient="records"),
        }

    # 2. OCR worst & best test pages
    worst_ocr = ocr_eval_df.sort_values("mean_text_similarity", ascending=True).head(5)
    best_ocr = ocr_eval_df.sort_values("mean_text_similarity", ascending=False).head(3)

    # 3. TrustDoc RapidOCR QA qualitative categories
    ex_by_id = {ex.example_id: ex for ex in test_examples}
    caught_hallucinations: list[dict[str, Any]] = []
    missed_hallucinations: list[dict[str, Any]] = []
    false_abstentions: list[dict[str, Any]] = []
    good_answers: list[dict[str, Any]] = []

    for dec in ocr_decisions:
        ex = ex_by_id[dec.example_id]
        anls = anls_score(dec.predicted_answer, ex.answers) if ex.is_answerable else 0.0
        rec = {
            "example_id": dec.example_id,
            "document_id": dec.document_id,
            "question": ex.question,
            "gold_answers": ex.answers,
            "is_answerable": ex.is_answerable,
            "predicted_answer": dec.predicted_answer,
            "anls": anls,
            "raw_confidence": dec.raw_confidence,
            "reliability_score": dec.reliability_score,
            "decision": dec.decision,
            "reasons": dec.reasons,
            "nli_support_margin": dec.signals.nli_support_margin,
            "qa_spatial_proximity": dec.signals.qa_spatial_proximity,
            "question_token_coverage": dec.signals.question_token_coverage,
        }
        if not ex.is_answerable and dec.predicted_answer.strip():
            if dec.decision == "ABSTAIN" and dec.raw_confidence >= 0.6:
                caught_hallucinations.append(rec)
            elif dec.decision == "ANSWER":
                missed_hallucinations.append(rec)
        elif ex.is_answerable:
            if anls >= 0.8 and dec.decision == "ABSTAIN":
                false_abstentions.append(rec)
            elif anls >= 0.8 and dec.decision == "ANSWER":
                good_answers.append(rec)

    caught_hallucinations.sort(key=lambda r: -r["raw_confidence"])
    missed_hallucinations.sort(key=lambda r: -r["reliability_score"])
    false_abstentions.sort(key=lambda r: r["reliability_score"])
    good_answers.sort(key=lambda r: -r["reliability_score"])

    reason_counts: dict[str, int] = {}
    for dec in ocr_decisions:
        if dec.decision in ("ABSTAIN", "REVIEW"):
            for r in dec.reasons:
                reason_counts[r] = reason_counts.get(r, 0) + 1

    summary = {
        "entity_error_summary": entity_summary,
        "worst_ocr_docs": worst_ocr.to_dict(orient="records"),
        "best_ocr_docs": best_ocr.to_dict(orient="records"),
        "qa_rapidocr_error_categories": {
            "caught_high_conf_hallucinations_count": len(caught_hallucinations),
            "missed_unanswerable_in_answer_bucket_count": len(missed_hallucinations),
            "false_abstentions_on_correct_answerable_count": len(false_abstentions),
            "verified_correct_answers_count": len(good_answers),
            "top_abstention_review_reasons": sorted(
                reason_counts.items(), key=lambda kv: -kv[1]
            ),
            "caught_hallucination_examples": caught_hallucinations[:5],
            "missed_hallucination_examples": missed_hallucinations[:5],
            "false_abstention_examples": false_abstentions[:5],
            "verified_correct_examples": good_answers[:3],
        },
    }
    (output_dir / "error_analysis_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run locked Phase 12 evaluation on FUNSD test.")
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    output_dir = Path(cfg["output"]["directory"])
    output_dir.mkdir(parents=True, exist_ok=True)

    splits = json.loads(Path(cfg["dataset"]["split_config"]).read_text(encoding="utf-8"))
    train_ids: list[str] = splits["train"]
    val_ids: list[str] = splits["validation"]
    test_ids: list[str] = splits["test"]

    assert set(test_ids).isdisjoint(set(train_ids) | set(val_ids))

    raw_root = Path(cfg["dataset"]["raw_path"])
    train_val_ds = FUNSDDataset(raw_root, split="train")
    train_val_docs = {doc.document_id: doc for doc in train_val_ds}

    test_ds = FUNSDDataset(raw_root, split="test")
    test_docs_by_id = {doc.document_id: doc for doc in test_ds}
    test_docs = [test_docs_by_id[did] for did in test_ids]
    print(f"Loaded official FUNSD held-out test split: {len(test_docs)} documents.")

    device = select_device()
    print(f"Using execution device: {device}")

    # Step 1: Test OCR extraction & evaluation
    ocr_test_docs, ocr_summary, ocr_eval_df = run_test_ocr(cfg, test_docs, output_dir)
    print("\n===== HELD-OUT TEST OCR SUMMARY =====")
    print(json.dumps(ocr_summary, indent=2))

    # Step 2: Held-out Entity Classification + Validation Temperature Scaling
    entity_rows = run_test_entity_classification(
        cfg,
        train_val_docs,
        train_ids,
        val_ids,
        test_docs,
        ocr_test_docs,
        device,
        output_dir,
    )
    entity_df = pd.DataFrame(entity_rows)
    entity_df.to_csv(output_dir / "entity_test_comparison.csv", index=False)
    print("\n===== HELD-OUT TEST ENTITY CLASSIFICATION =====")
    print(entity_df.to_string(index=False))

    # Step 3: Held-out QA Benchmark Construction & Evidence Retrieval
    test_qa_examples = build_funsd_qa_examples(
        test_docs,
        unanswerable_ratio=cfg["dataset"]["unanswerable_ratio"],
        seed=cfg["dataset"]["seed"],
    )
    ans_cnt = sum(1 for ex in test_qa_examples if ex.is_answerable)
    unans_cnt = len(test_qa_examples) - ans_cnt
    print(f"\nHeld-out Test QA Set: {len(test_qa_examples)} queries ({ans_cnt} ans, {unans_cnt} unans)")
    (output_dir / "funsd_test_qa_examples.json").write_text(
        json.dumps([ex.model_dump() for ex in test_qa_examples], indent=2),
        encoding="utf-8",
    )

    oracle_regions = {did: build_oracle_regions(test_docs_by_id[did]) for did in test_ids}
    ocr_regions = {did: build_ocr_regions(ocr_test_docs[did]) for did in test_ids}

    rcfg = cfg["retrieval"]
    dense_encoder = DenseMiniLMRetriever(
        model_name=rcfg["dense_model_name"],
        device=device,
    )
    oracle_ret_map, oracle_ret_rows = run_test_retrieval(
        test_qa_examples, oracle_regions, dense_encoder, rcfg
    )
    ocr_ret_map, ocr_ret_rows = run_test_retrieval(
        test_qa_examples, ocr_regions, dense_encoder, rcfg
    )
    ret_df = pd.DataFrame(
        [{"source": "oracle", **r} for r in oracle_ret_rows]
        + [{"source": "rapidocr", **r} for r in ocr_ret_rows]
    )
    ret_df.to_csv(output_dir / "retrieval_test_comparison.csv", index=False)
    print("\n===== HELD-OUT TEST RETRIEVAL =====")
    print(ret_df.to_string(index=False))
    del dense_encoder
    release_memory(device)

    # Step 4: Held-out Document QA Baselines
    qcfg = cfg["qa_models"]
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

    full_oracle_ret = {
        ex.example_id: [
            RetrievedRegion(region=r, score=1.0, rank=idx)
            for idx, r in enumerate(oracle_regions[ex.document_id], start=1)
        ]
        for ex in test_qa_examples
    }
    full_ocr_ret = {
        ex.example_id: [
            RetrievedRegion(region=r, score=1.0, rank=idx)
            for idx, r in enumerate(ocr_regions[ex.document_id], start=1)
        ]
        for ex in test_qa_examples
    }

    qa_runs: list[tuple[str, str, str, dict[str, list[RetrievedRegion]]]] = [
        ("roberta_squad2", "oracle", "dense_spatial", oracle_ret_map["dense_spatial"]),
        ("roberta_squad2", "rapidocr", "dense_spatial", ocr_ret_map["dense_spatial"]),
        ("layoutlm_docqa", "oracle", "dense_spatial", oracle_ret_map["dense_spatial"]),
        ("layoutlm_docqa", "rapidocr", "dense_spatial", ocr_ret_map["dense_spatial"]),
        ("layoutlm_docqa", "oracle", "full_page_oracle", full_oracle_ret),
        ("layoutlm_docqa", "rapidocr", "full_page_rapidocr", full_ocr_ret),
    ]

    qa_rows: list[dict[str, Any]] = []
    qa_preds_by_tag: dict[str, list[QAPrediction]] = {}
    for model_key, src, ret_name, ret_dict in qa_runs:
        preds: list[QAPrediction] = []
        for ex in test_qa_examples:
            retrieved = ret_dict[ex.example_id]
            doc = test_docs_by_id[ex.document_id]
            if model_key == "roberta_squad2":
                preds.append(roberta_qa.predict(ex, retrieved, format_evidence_context(retrieved)))
            else:
                preds.append(layoutlm_qa.predict(ex, retrieved, doc.width, doc.height))

        raw_m = evaluate_qa_predictions(test_qa_examples, preds, confidence_threshold=None)
        thr_m = evaluate_qa_predictions(test_qa_examples, preds, confidence_threshold=0.5)
        qa_rows.append(
            {
                "qa_model": model_key,
                "source": src,
                "retriever": ret_name,
                **raw_m,
                "anls_at_conf_0.5": thr_m["answerable_anls"],
                "unsupported_at_conf_0.5": thr_m["unsupported_answer_rate"],
            }
        )
        qa_preds_by_tag[f"{model_key}__{src}__{ret_name}"] = preds

    qa_df = pd.DataFrame(qa_rows)
    qa_df.to_csv(output_dir / "qa_test_comparison.csv", index=False)
    (output_dir / "qa_test_predictions.json").write_text(
        json.dumps(
            {tag: [p.model_dump() for p in plist] for tag, plist in qa_preds_by_tag.items()},
            indent=2,
        ),
        encoding="utf-8",
    )
    print("\n===== HELD-OUT TEST DOCUMENT QA =====")
    print(qa_df.to_string(index=False))
    del roberta_qa, layoutlm_qa
    release_memory(device)

    # Step 5: TrustDoc Verification Signals & Frozen Selective Answering Evaluation
    vcfg = cfg["verification_and_calibration"]
    nli_verifier = NLIVerifier(
        model_name=vcfg["nli_model_name"],
        device=device,
        max_length=vcfg["nli_max_length"],
    )

    ocr_quality = {did: ocr_test_docs[did].quality for did in test_ids}
    oracle_quality: dict[str, DocumentQualityMetrics] = {}
    for did in test_ids:
        img_q = compute_image_quality(test_docs_by_id[did].image_path)
        oracle_quality[did] = DocumentQualityMetrics(
            **{
                **ocr_quality[did].model_dump(),
                "mean_ocr_confidence": 1.0,
                "min_ocr_confidence": 1.0,
                "low_conf_ratio": 0.0,
                "laplacian_variance": float(img_q["laplacian_variance"]),
            }
        )

    oracle_test_sigs_df, oracle_test_sigs = extract_verification_signals_batch(
        test_qa_examples,
        qa_preds_by_tag["layoutlm_docqa__oracle__full_page_oracle"],
        oracle_regions,
        oracle_quality,
        nli_verifier,
        batch_size=vcfg["nli_batch_size"],
    )
    ocr_test_sigs_df, ocr_test_sigs = extract_verification_signals_batch(
        test_qa_examples,
        qa_preds_by_tag["layoutlm_docqa__rapidocr__full_page_rapidocr"],
        ocr_regions,
        ocr_quality,
        nli_verifier,
        batch_size=vcfg["nli_batch_size"],
    )

    # Load frozen validation data to fit comparison baselines & oracle estimator (zero leakage)
    val_examples = [
        QAExample(**item) for item in json.loads(Path(vcfg["val_qa_examples"]).read_text(encoding="utf-8"))
    ]
    val_preds_raw = json.loads(Path(vcfg["val_qa_predictions"]).read_text(encoding="utf-8"))
    val_oracle_ans_map = {
        p["example_id"]: p["predicted_answer"]
        for p in val_preds_raw["layoutlm_docqa__oracle__full_page_oracle"]
    }
    val_oracle_corr = build_val_correctness(
        val_examples, val_oracle_ans_map, vcfg["anls_correct_threshold"]
    )
    val_oracle_sigs_df = pd.read_csv(vcfg["val_oracle_signals"])

    val_ocr_decisions = json.loads(Path(vcfg["val_rapidocr_decisions"]).read_text(encoding="utf-8"))
    val_ocr_ans_map = {d["example_id"]: d["predicted_answer"] for d in val_ocr_decisions}
    val_ocr_corr = build_val_correctness(
        val_examples, val_ocr_ans_map, vcfg["anls_correct_threshold"]
    )
    val_ocr_sigs_df = pd.read_csv(vcfg["val_rapidocr_signals"])

    frozen_ocr_estimator, _, _ = TrustDocPipeline.load_estimator(
        Path(vcfg["frozen_rapidocr_estimator"])
    )

    oracle_rel_df, oracle_meta, _ = evaluate_frozen_reliability_track(
        "layoutlm_full_page_oracle",
        test_qa_examples,
        qa_preds_by_tag["layoutlm_docqa__oracle__full_page_oracle"],
        oracle_test_sigs_df,
        oracle_test_sigs,
        val_oracle_sigs_df,
        val_oracle_corr,
        cfg,
        output_dir,
        frozen_trustdoc_estimator=None,
    )
    ocr_rel_df, ocr_meta, ocr_decisions = evaluate_frozen_reliability_track(
        "layoutlm_full_page_rapidocr",
        test_qa_examples,
        qa_preds_by_tag["layoutlm_docqa__rapidocr__full_page_rapidocr"],
        ocr_test_sigs_df,
        ocr_test_sigs,
        val_ocr_sigs_df,
        val_ocr_corr,
        cfg,
        output_dir,
        frozen_trustdoc_estimator=frozen_ocr_estimator,
    )

    # Step 6: Extract real failure cases for qualitative error analysis
    error_summary = build_error_analysis_summary(
        output_dir, ocr_eval_df, test_qa_examples, ocr_decisions
    )

    final_summary = {
        "experiment_id": cfg["experiment_id"],
        "device": str(device),
        "test_documents": len(test_docs),
        "test_entities": int(sum(len(d.entities) for d in test_docs)),
        "test_qa_queries": len(test_qa_examples),
        "test_qa_answerable": ans_cnt,
        "test_qa_unanswerable": unans_cnt,
        "ocr_summary": ocr_summary,
        "entity_comparison": entity_rows,
        "oracle_selective_meta": oracle_meta,
        "rapidocr_selective_meta": ocr_meta,
        "error_counts": {
            k: v
            for k, v in error_summary["qa_rapidocr_error_categories"].items()
            if k.endswith("_count")
        },
    }
    (output_dir / "results.json").write_text(json.dumps(final_summary, indent=2), encoding="utf-8")

    print("\n===== HELD-OUT TEST SELECTIVE QA (ORACLE) =====")
    print(oracle_rel_df.to_string(index=False))
    print("\n===== HELD-OUT TEST SELECTIVE QA (RAPIDOCR + FROZEN TRUSTDOC) =====")
    print(ocr_rel_df.to_string(index=False))
    print("\n===== HELD-OUT TEST 3-WAY POLICY (RAPIDOCR) =====")
    print(json.dumps(ocr_meta["policy_3way"], indent=2))
    print(f"\nFinal held-out test artifacts saved to: {output_dir}")


if __name__ == "__main__":
    main()
