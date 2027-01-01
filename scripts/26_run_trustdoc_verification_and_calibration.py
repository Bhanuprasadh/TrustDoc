import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image
from transformers import LayoutLMv3ForTokenClassification, LayoutLMv3Processor

from trustdoc.core import (
    ALL_SIGNAL_COLUMNS,
    SIGNAL_GROUPS,
    TemperatureScaler,
    apply_selective_policy,
    evaluate_qa_reliability,
    explain_signals,
    fit_predict_oof_reliability,
    probabilities_to_logits,
)
from trustdoc.datasets.funsd import FUNSDDataset
from trustdoc.datasets.funsd_entities import extract_ocr_word_sequence
from trustdoc.evaluation import (
    FUNSD_LABELS,
    compute_classification_metrics,
    compute_reliability_summary,
)
from trustdoc.models.transformers import (
    encode_document_chunks,
    predict_entity_probabilities,
)
from trustdoc.ocr import RapidOCRExtractor
from trustdoc.preprocessing import apply_synthetic_degradation, compute_image_quality
from trustdoc.qa import LayoutLMDocQABaseline, anls_score
from trustdoc.retrieval import build_ocr_regions, build_oracle_regions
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
from trustdoc.verification import (
    NLIVerifier,
    build_verification_hypothesis,
    build_verification_premise,
    compute_answer_grounding_signals,
    compute_question_grounding_signals,
)

CONFIG = Path("configs/experiments/trustdoc_verification_and_selective.yaml")


def select_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def extract_signals_for_track(
    examples: list[QAExample],
    predictions: list[QAPrediction],
    regions_by_doc: dict[str, list[DocumentRegion]],
    quality_by_doc: dict[str, DocumentQualityMetrics],
    nli_verifier: NLIVerifier,
    batch_size: int = 16,
) -> tuple[pd.DataFrame, list[VerificationSignals]]:
    """Compute all 14 verification, grounding, NLI, and quality signals per query."""
    preds_by_id = {p.example_id: p for p in predictions}
    premises_hypotheses: list[tuple[str, str]] = []
    pair_indices: list[int] = []
    partial: list[dict[str, float]] = []

    for idx, ex in enumerate(examples):
        pred = preds_by_id[ex.example_id]
        regions = regions_by_doc[ex.document_id]
        qual = quality_by_doc[ex.document_id]

        q_tok_cov, q_char_sim, anchor_reg = compute_question_grounding_signals(
            ex.question_text_raw,
            regions,
        )
        ans_match, prox, aligned, ans_reg = compute_answer_grounding_signals(
            pred.predicted_answer,
            anchor_reg,
            regions,
        )

        has_ans = 1.0 if pred.predicted_answer.strip() else 0.0
        margin_sig = (
            float(1.0 / (1.0 + np.exp(-pred.score_margin)))
            if pred.score_margin is not None
            else pred.confidence
        )

        partial.append(
            {
                "raw_confidence": float(pred.confidence),
                "score_margin_sigmoid": margin_sig,
                "has_answer": has_ans,
                "question_token_coverage": q_tok_cov,
                "question_char_similarity": q_char_sim,
                "answer_region_match": ans_match,
                "qa_spatial_proximity": prox,
                "same_row_or_column": aligned,
                "nli_entailment": 0.0,
                "nli_contradiction": 0.0,
                "nli_support_margin": -1.0,
                "mean_ocr_confidence": float(qual.mean_ocr_confidence),
                "low_conf_ratio": float(qual.low_conf_ratio),
                "normalized_sharpness": float(min(1.0, qual.laplacian_variance / 5000.0)),
            }
        )

        if has_ans > 0.5:
            premise = build_verification_premise(anchor_reg, ans_reg, regions)
            hypothesis = build_verification_hypothesis(ex.question, pred.predicted_answer)
            premises_hypotheses.append((premise, hypothesis))
            pair_indices.append(idx)

    nli_scores = nli_verifier.score_pairs(premises_hypotheses, batch_size=batch_size)
    for idx, (entail, contra) in zip(pair_indices, nli_scores, strict=True):
        partial[idx]["nli_entailment"] = entail
        partial[idx]["nli_contradiction"] = contra
        partial[idx]["nli_support_margin"] = entail - contra

    signals_objs = [VerificationSignals(**row) for row in partial]
    df = pd.DataFrame([s.model_dump() for s in signals_objs])
    return df, signals_objs


def run_oof_temperature_scaling(
    raw_confidences: np.ndarray,
    correctness: np.ndarray,
    doc_ids: list[str],
    n_splits: int = 5,
) -> np.ndarray:
    """Out-of-fold binary Temperature Scaling on raw model confidence."""
    from sklearn.model_selection import GroupKFold

    clipped = np.clip(raw_confidences, 1e-6, 1.0 - 1e-6)
    logits = probabilities_to_logits(np.column_stack([1.0 - clipped, clipped]))
    groups = np.asarray(doc_ids)
    gkf = GroupKFold(n_splits=n_splits)
    oof = np.zeros(len(raw_confidences), dtype=np.float64)
    for train_idx, val_idx in gkf.split(logits, correctness, groups=groups):
        scaler = TemperatureScaler().fit(logits[train_idx], correctness[train_idx])
        oof[val_idx] = scaler.predict_proba(logits[val_idx])[:, 1]
    return oof


def evaluate_track(
    track_name: str,
    examples: list[QAExample],
    predictions: list[QAPrediction],
    signals_df: pd.DataFrame,
    signals_objs: list[VerificationSignals],
    cfg: dict[str, Any],
    output_dir: Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run all reliability baselines, TrustDoc estimator, and ablations for a QA track."""
    ccfg = cfg["calibration"]
    preds_by_id = {p.example_id: p for p in predictions}
    doc_ids = [ex.document_id for ex in examples]
    target_covs = tuple(ccfg["target_coverages"])

    # Binary target: 1 iff query is answerable AND predicted answer achieves ANLS >= 0.5
    correctness = np.asarray(
        [
            1
            if (
                ex.is_answerable
                and anls_score(preds_by_id[ex.example_id].predicted_answer, ex.answers)
                >= ccfg["anls_correct_threshold"]
            )
            else 0
            for ex in examples
        ],
        dtype=np.int64,
    )

    raw_conf = signals_df["raw_confidence"].to_numpy(dtype=np.float64)
    temp_scaled = run_oof_temperature_scaling(
        raw_conf, correctness, doc_ids, n_splits=ccfg["n_splits"]
    )
    kamath_scores, _ = fit_predict_oof_reliability(
        signals_df,
        correctness,
        doc_ids,
        feature_columns=SIGNAL_GROUPS["base_uncertainty"],
        n_splits=ccfg["n_splits"],
        c=ccfg["logistic_c"],
    )
    verif_cols = (
        SIGNAL_GROUPS["evidence_relevance"]
        + SIGNAL_GROUPS["spatial_grounding"]
        + SIGNAL_GROUPS["nli_consistency"]
    )
    verif_only_scores, _ = fit_predict_oof_reliability(
        signals_df,
        correctness,
        doc_ids,
        feature_columns=verif_cols,
        n_splits=ccfg["n_splits"],
        c=ccfg["logistic_c"],
    )
    trustdoc_scores, coefs = fit_predict_oof_reliability(
        signals_df,
        correctness,
        doc_ids,
        feature_columns=ALL_SIGNAL_COLUMNS,
        n_splits=ccfg["n_splits"],
        c=ccfg["logistic_c"],
    )

    methods: dict[str, np.ndarray] = {
        "1_base_confidence": raw_conf,
        "2_temperature_scaling": temp_scaled,
        "3_confidence_calibrator_only": kamath_scores,
        "4_verification_signals_only": verif_only_scores,
        "5_trustdoc_multi_signal": trustdoc_scores,
    }

    # Leave-one-group-out ablations
    for group_name in SIGNAL_GROUPS:
        ablation_cols = [c for c in ALL_SIGNAL_COLUMNS if c not in SIGNAL_GROUPS[group_name]]
        scores_abl, _ = fit_predict_oof_reliability(
            signals_df,
            correctness,
            doc_ids,
            feature_columns=ablation_cols,
            n_splits=ccfg["n_splits"],
            c=ccfg["logistic_c"],
        )
        methods[f"ablation_no_{group_name}"] = scores_abl

    rows: list[dict[str, Any]] = []
    for method_name, scores in methods.items():
        m = evaluate_qa_reliability(
            examples,
            predictions,
            scores,
            correctness,
            target_coverages=target_covs,
        )
        rows.append({"track": track_name, "method": method_name, **m})

    # Three-way policy breakdown on TrustDoc scores
    decisions: list[TrustDecisionRecord] = []
    for idx, ex in enumerate(examples):
        pred = preds_by_id[ex.example_id]
        sig = signals_objs[idx]
        dec = apply_selective_policy(
            float(trustdoc_scores[idx]),
            has_answer=bool(pred.predicted_answer.strip()),
            tau_low=ccfg["policy_tau_low"],
            tau_high=ccfg["policy_tau_high"],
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
        sub_corr = correctness[idxs]
        unans_cnt = sum(1 for i in idxs if not examples[i].is_answerable)
        policy_stats[outcome] = {
            "count": len(idxs),
            "fraction": len(idxs) / len(examples),
            "valid_answer_precision": float(np.mean(sub_corr)),
            "unanswerable_fraction_in_bucket": unans_cnt / len(idxs),
        }

    track_dir = output_dir / track_name
    track_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(track_dir / "reliability_comparison.csv", index=False)
    signals_df.to_csv(track_dir / "verification_signals.csv", index=False)
    (track_dir / "decisions.json").write_text(
        json.dumps([d.model_dump() for d in decisions], indent=2),
        encoding="utf-8",
    )

    # Risk-Coverage comparison plot (Base Confidence vs TrustDoc)
    fig, ax = plt.subplots(figsize=(7, 5))
    for label, sc in (
        ("Base Confidence", raw_conf),
        ("Confidence Calibrator", kamath_scores),
        ("TrustDoc Multi-Signal", trustdoc_scores),
    ):
        order = np.argsort(-sc, kind="mergesort")
        covs = np.arange(1, len(correctness) + 1) / len(correctness)
        risks = np.cumsum(1.0 - correctness[order]) / np.arange(1, len(correctness) + 1)
        ax.plot(covs, risks, label=label)
    ax.set_xlabel("Coverage")
    ax.set_ylabel("Selective Risk (1 - Valid Answer Rate)")
    ax.set_title(f"Selective QA Risk-Coverage ({track_name})")
    ax.set_xlim(0.05, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(track_dir / "qa_risk_coverage_comparison.png", dpi=300)
    plt.close(fig)

    return pd.DataFrame(rows), {"coefficients": coefs, "policy_3way": policy_stats}


def run_entity_classification_oof_calibration(output_dir: Path) -> dict[str, Any]:
    """Verify Out-of-Fold Temperature Scaling on FUNSD-LAYOUTLMV3-NOIMG-001."""
    pred_path = Path("artifacts/experiments/FUNSD-LAYOUTLMV3-NOIMG-001/validation_predictions.csv")
    df = pd.read_csv(pred_path)
    probs = df[[f"probability_{lbl}" for lbl in FUNSD_LABELS]].to_numpy(dtype=np.float64)
    targets = pd.Categorical(df["actual_class"], categories=list(FUNSD_LABELS)).codes
    logits = probabilities_to_logits(probs)
    doc_ids = df["document_id"].astype(str).to_numpy()

    from sklearn.model_selection import GroupKFold

    gkf = GroupKFold(n_splits=5)
    oof_probs = np.zeros_like(probs)
    temps: list[float] = []
    for train_idx, val_idx in gkf.split(logits, targets, groups=doc_ids):
        scaler = TemperatureScaler().fit(logits[train_idx], targets[train_idx])
        temps.append(scaler.temperature)
        oof_probs[val_idx] = scaler.predict_proba(logits[val_idx])

    raw_rel, _, _ = compute_reliability_summary(targets, probs)
    cal_rel, _, _ = compute_reliability_summary(targets, oof_probs)
    summary = {
        "mean_temperature": float(np.mean(temps)),
        "raw": raw_rel.model_dump(),
        "oof_temperature_scaled": cal_rel.model_dump(),
    }
    (output_dir / "entity_oof_temperature_scaling.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return summary


def run_synthetic_degradation_benchmark(
    cfg: dict[str, Any],
    docs_by_id: dict[str, Any],
    val_ids: list[str],
    output_dir: Path,
) -> pd.DataFrame:
    """Measure OCR quality & LayoutLMv3 degradation under synthetic scan corruptions."""
    dcfg = cfg["degradation_benchmark"]
    subset_ids = val_ids[: dcfg["max_docs"]]
    extractor = RapidOCRExtractor()

    processor = LayoutLMv3Processor.from_pretrained(dcfg["layoutlmv3_model_name"], apply_ocr=False)
    model = LayoutLMv3ForTokenClassification.from_pretrained(
        dcfg["layoutlmv3_model_name"], num_labels=len(FUNSD_LABELS)
    )
    model.load_state_dict(torch.load(dcfg["layoutlmv3_checkpoint"], map_location="cpu"))
    model.eval()

    conditions: list[dict[str, Any]] = [{"mode": "clean", "severity": 0.0}] + list(dcfg["modes"])
    rows: list[dict[str, Any]] = []

    for cond in conditions:
        mode = cond["mode"]
        severity = float(cond["severity"])
        seqs = []
        chunks = []
        ocr_confs = []
        sharpness_vals = []

        for doc_idx, did in enumerate(subset_ids):
            funsd_doc = docs_by_id[did]
            with Image.open(funsd_doc.image_path) as raw_img:
                img_arr = np.asarray(raw_img.convert("RGB"), dtype=np.uint8)
            if mode != "clean":
                img_arr = apply_synthetic_degradation(
                    img_arr, mode=mode, severity=severity, seed=dcfg["seed"] + doc_idx
                )
            ocr_doc = extractor.extract(img_arr, document_id=did)
            ocr_confs.append(ocr_doc.quality.mean_ocr_confidence)
            sharpness_vals.append(ocr_doc.quality.laplacian_variance)

            seq = extract_ocr_word_sequence(funsd_doc, ocr_doc)
            seqs.append(seq)
            chunks.extend(
                encode_document_chunks(
                    doc_idx,
                    funsd_doc,
                    seq,
                    tokenizer=processor.tokenizer,
                    processor=processor,
                    use_image=True,
                )
            )

        probs, targets, _, _, _ = predict_entity_probabilities(
            model, chunks, seqs, device=torch.device("cpu"), batch_size=4
        )
        cls_m, _, _ = compute_classification_metrics(targets, probs, labels=FUNSD_LABELS)
        rel_m, _, _ = compute_reliability_summary(targets, probs)
        rows.append(
            {
                "condition": f"{mode}_{severity}" if mode != "clean" else "clean",
                "docs": len(subset_ids),
                "mean_laplacian_variance": float(np.mean(sharpness_vals)),
                "mean_ocr_confidence": float(np.mean(ocr_confs)),
                "accuracy": cls_m.accuracy,
                "macro_f1": cls_m.macro_f1,
                "ece_10_bins": rel_m.ece_10_bins,
                "aurc": rel_m.aurc,
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(output_dir / "synthetic_degradation_benchmark.csv", index=False)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run TrustDoc Verification, Calibration & Selective QA.")
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    output_dir = Path(config["output"]["directory"])
    output_dir.mkdir(parents=True, exist_ok=True)

    splits = json.loads(Path(config["dataset"]["split_config"]).read_text(encoding="utf-8"))
    val_ids: list[str] = splits["validation"]
    dataset = FUNSDDataset(Path(config["dataset"]["raw_path"]), split="train")
    docs_by_id = {doc.document_id: doc for doc in dataset}

    examples = [
        QAExample(**item)
        for item in json.loads(Path(config["dataset"]["qa_examples_path"]).read_text(encoding="utf-8"))
    ]
    raw_preds_map = json.loads(Path(config["dataset"]["qa_predictions_path"]).read_text(encoding="utf-8"))

    oracle_regions = {did: build_oracle_regions(docs_by_id[did]) for did in val_ids}
    ocr_raw = json.loads(
        (Path(config["dataset"]["ocr_cache_path"]) / "validation.json").read_text(encoding="utf-8")
    )
    ocr_docs = {item["document_id"]: OCRDocumentResult(**item) for item in ocr_raw}
    ocr_regions = {did: build_ocr_regions(ocr_docs[did]) for did in val_ids}
    quality_by_doc = {did: ocr_docs[did].quality for did in val_ids}

    # For oracle regions, preserve image sharpness while setting OCR confidence = 1.0
    oracle_quality = {
        did: DocumentQualityMetrics(
            **{
                **quality_by_doc[did].model_dump(),
                "mean_ocr_confidence": 1.0,
                "min_ocr_confidence": 1.0,
                "low_conf_ratio": 0.0,
            }
        )
        for did in val_ids
    }
    for did in val_ids:
        img_q = compute_image_quality(docs_by_id[did].image_path)
        oracle_quality[did] = oracle_quality[did].model_copy(
            update={"laplacian_variance": float(img_q["laplacian_variance"])}
        )

    device = select_device()
    nli_verifier = NLIVerifier(
        model_name=config["verifier"]["nli_model_name"],
        device=device,
        max_length=config["verifier"]["max_length"],
    )

    # Track 1: LayoutLM-DocQA Full-Page Oracle
    oracle_preds = [
        QAPrediction(**item)
        for item in raw_preds_map["layoutlm_docqa__oracle__full_page_oracle"]
    ]
    oracle_df, oracle_sigs = extract_signals_for_track(
        examples,
        oracle_preds,
        oracle_regions,
        oracle_quality,
        nli_verifier,
        batch_size=config["verifier"]["batch_size"],
    )
    oracle_comp, oracle_meta = evaluate_track(
        "layoutlm_full_page_oracle",
        examples,
        oracle_preds,
        oracle_df,
        oracle_sigs,
        config,
        output_dir,
    )

    # Track 2: LayoutLM-DocQA Full-Page RapidOCR (run fresh on cached OCR lines)
    layoutlm_qa = LayoutLMDocQABaseline(device=device)
    ocr_preds: list[QAPrediction] = []
    for ex in examples:
        doc = docs_by_id[ex.document_id]
        regs = [
            RetrievedRegion(region=r, score=1.0, rank=idx)
            for idx, r in enumerate(ocr_regions[ex.document_id], start=1)
        ]
        ocr_preds.append(layoutlm_qa.predict(ex, regs, doc.width, doc.height))

    ocr_df, ocr_sigs = extract_signals_for_track(
        examples,
        ocr_preds,
        ocr_regions,
        quality_by_doc,
        nli_verifier,
        batch_size=config["verifier"]["batch_size"],
    )
    ocr_comp, ocr_meta = evaluate_track(
        "layoutlm_full_page_rapidocr",
        examples,
        ocr_preds,
        ocr_df,
        ocr_sigs,
        config,
        output_dir,
    )

    # Track 3: Entity Classification OOF Temperature Scaling + Synthetic Degradation
    ent_cal = run_entity_classification_oof_calibration(output_dir)
    deg_df = run_synthetic_degradation_benchmark(config, docs_by_id, val_ids, output_dir)

    summary = {
        "experiment_id": config["experiment_id"],
        "device": str(device),
        "oracle_track": oracle_meta,
        "rapidocr_track": ocr_meta,
        "entity_oof_temperature_scaling": ent_cal,
        "degradation_benchmark": deg_df.to_dict(orient="records"),
    }
    (output_dir / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n===== TRACK 1: FULL-PAGE ORACLE SELECTIVE QA =====")
    print(oracle_comp.to_string(index=False))
    print("\n===== TRACK 2: FULL-PAGE RAPIDOCR SELECTIVE QA =====")
    print(ocr_comp.to_string(index=False))
    print("\n===== ENTITY OOF TEMPERATURE SCALING =====")
    print(json.dumps(ent_cal, indent=2))
    print("\n===== SYNTHETIC SCAN DEGRADATION BENCHMARK =====")
    print(deg_df.to_string(index=False))


if __name__ == "__main__":
    main()
