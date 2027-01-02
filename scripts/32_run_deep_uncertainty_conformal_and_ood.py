import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import yaml

from trustdoc.core import (
    ALL_SIGNAL_COLUMNS,
    MultiSignalReliabilityEstimator,
    NeuralReliabilityEstimator,
    SplitConformalRiskController,
    TemperatureScaler,
    evaluate_conformal_threshold,
    evaluate_qa_reliability,
    fit_predict_oof_reliability,
    predict_qa_with_mc_dropout,
    probabilities_to_logits,
)
from trustdoc.datasets.funsd import FUNSDDataset
from trustdoc.evaluation.statistics import mcnemar_test, paired_bootstrap_ci
from trustdoc.qa import LayoutLMDocQABaseline, anls_score
from trustdoc.retrieval import build_ocr_regions, build_oracle_regions
from trustdoc.schemas import (
    DocumentQualityMetrics,
    DocumentRegion,
    OCRDocumentResult,
    QAExample,
    QAPrediction,
    RetrievedRegion,
)
from trustdoc.verification import NLIVerifier, extract_verification_signals_batch

DEFAULT_CONFIG = Path("configs/experiments/deep_uncertainty_conformal_and_ood.yaml")
KAMATH_COLS = ("raw_confidence", "score_margin_sigmoid", "has_answer")


def _load_external_split(
    split_dir: Path,
) -> tuple[
    list[QAExample],
    dict[str, list[DocumentRegion]],
    dict[str, DocumentQualityMetrics],
    dict[str, list[DocumentRegion]],
    dict[str, DocumentQualityMetrics],
    dict[str, tuple[int, int]],
]:
    examples = [
        QAExample(**row)
        for row in json.loads((split_dir / "qa_examples.json").read_text(encoding="utf-8"))
    ]
    oracle_raw = json.loads((split_dir / "oracle_regions.json").read_text(encoding="utf-8"))
    ocr_raw = json.loads((split_dir / "test_ocr.json").read_text(encoding="utf-8"))

    oracle_regions: dict[str, list[DocumentRegion]] = {}
    oracle_quality: dict[str, DocumentQualityMetrics] = {}
    doc_dims: dict[str, tuple[int, int]] = {}
    for item in oracle_raw:
        did = item["document_id"]
        w, h = int(item["width"]), int(item["height"])
        doc_dims[did] = (w, h)
        oracle_regions[did] = [DocumentRegion(**r) for r in item["oracle_regions"]]

    ocr_regions: dict[str, list[DocumentRegion]] = {}
    ocr_quality: dict[str, DocumentQualityMetrics] = {}
    for item in ocr_raw:
        ocr_doc = OCRDocumentResult(**item)
        did = ocr_doc.document_id
        ocr_regions[did] = build_ocr_regions(ocr_doc)
        ocr_quality[did] = ocr_doc.quality
        oracle_quality[did] = DocumentQualityMetrics(
            width=ocr_doc.quality.width,
            height=ocr_doc.quality.height,
            laplacian_variance=ocr_doc.quality.laplacian_variance,
            mean_intensity=ocr_doc.quality.mean_intensity,
            contrast_std=ocr_doc.quality.contrast_std,
            foreground_ratio=ocr_doc.quality.foreground_ratio,
            ocr_line_count=len(oracle_regions.get(did, [])),
            mean_ocr_confidence=1.0,
            min_ocr_confidence=1.0,
            low_conf_ratio=0.0,
        )

    return examples, oracle_regions, oracle_quality, ocr_regions, ocr_quality, doc_dims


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


def _compute_validity_targets(
    examples: list[QAExample],
    predictions: list[QAPrediction],
    anls_threshold: float,
) -> np.ndarray:
    by_id = {p.example_id: p for p in predictions}
    return np.asarray(
        [
            1
            if (
                ex.is_answerable
                and anls_score(by_id[ex.example_id].predicted_answer, ex.answers)
                >= anls_threshold
            )
            else 0
            for ex in examples
        ],
        dtype=np.int64,
    )


def _oof_temp_scaling_scores(
    raw_conf: np.ndarray,
    targets: np.ndarray,
    doc_ids: list[str],
    n_splits: int = 5,
) -> np.ndarray:
    from sklearn.model_selection import GroupKFold

    groups = np.asarray(doc_ids)
    gkf = GroupKFold(n_splits=min(n_splits, len(np.unique(groups))))
    logits = probabilities_to_logits(np.column_stack([1.0 - raw_conf, raw_conf]))
    oof = np.zeros(len(raw_conf), dtype=np.float64)
    for tr, va in gkf.split(logits, targets, groups=groups):
        scaler = TemperatureScaler().fit(logits[tr], targets[tr])
        oof[va] = scaler.predict_proba(logits[va])[:, 1]
    return oof


def _oof_neural_scores(
    df: pd.DataFrame,
    targets: np.ndarray,
    doc_ids: list[str],
    ensemble_size: int,
    cfg_cal: dict[str, Any],
    seed: int,
) -> np.ndarray:
    from sklearn.model_selection import GroupKFold

    groups = np.asarray(doc_ids)
    gkf = GroupKFold(n_splits=min(int(cfg_cal["n_splits"]), len(np.unique(groups))))
    oof = np.zeros(len(df), dtype=np.float64)
    for tr, va in gkf.split(df, targets, groups=groups):
        est = NeuralReliabilityEstimator(
            feature_columns=ALL_SIGNAL_COLUMNS,
            hidden_dim=int(cfg_cal["neural_hidden_dim"]),
            dropout=float(cfg_cal["neural_dropout"]),
            lr=float(cfg_cal["neural_lr"]),
            epochs=int(cfg_cal["neural_epochs"]),
            ensemble_size=ensemble_size,
            seed=seed,
        ).fit(df.iloc[tr], targets[tr])
        oof[va] = est.predict_proba(df.iloc[va])
    return np.clip(oof, 0.0, 1.0)


def _extract_or_load_signals(
    cache_csv: Path,
    examples: list[QAExample],
    predictions: list[QAPrediction],
    regions_by_doc: dict[str, list[DocumentRegion]],
    quality_by_doc: dict[str, DocumentQualityMetrics],
    nli_verifier: NLIVerifier,
    structured_premise: bool,
) -> pd.DataFrame:
    if cache_csv.is_file():
        return pd.read_csv(cache_csv)
    df, _ = extract_verification_signals_batch(
        examples,
        predictions,
        regions_by_doc,
        quality_by_doc,
        nli_verifier,
        structured_premise=structured_premise,
    )
    cache_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache_csv, index=False)
    return df


def _summarize_methods(
    examples: list[QAExample],
    predictions: list[QAPrediction],
    targets: np.ndarray,
    method_scores: dict[str, np.ndarray],
) -> list[dict[str, Any]]:
    rows = []
    for name, scores in method_scores.items():
        m = evaluate_qa_reliability(
            examples, predictions, scores, targets, target_coverages=(0.3, 0.5, 0.7)
        )
        m["method"] = name
        rows.append(m)
    return rows


def main(config_path: Path = DEFAULT_CONFIG) -> None:
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    cal_cfg = cfg["calibration"]
    anls_thr = float(cal_cfg["anls_correct_threshold"])
    out_dir = Path(cfg["output"]["directory"])
    out_dir.mkdir(parents=True, exist_ok=True)

    funsd_cfg = cfg["funsd"]
    splits = json.loads(Path(funsd_cfg["split_config"]).read_text(encoding="utf-8"))
    train_ds = FUNSDDataset(Path(funsd_cfg["raw_path"]), split="train")
    test_ds = FUNSDDataset(Path(funsd_cfg["raw_path"]), split="test")
    train_split_docs = {d.document_id: d for d in [train_ds[i] for i in range(len(train_ds))]}
    test_split_docs = {d.document_id: d for d in [test_ds[i] for i in range(len(test_ds))]}

    val_docs = [train_split_docs[did] for did in splits["validation"]]
    test_docs = [test_split_docs[did] for did in splits["test"]]

    val_ocr_map = {
        item["document_id"]: OCRDocumentResult(**item)
        for item in json.loads(
            (Path(funsd_cfg["ocr_cache_path"]) / "validation.json").read_text(encoding="utf-8")
        )
    }
    test_ocr_map = {
        item["document_id"]: OCRDocumentResult(**item)
        for item in json.loads(
            (Path(funsd_cfg["ocr_cache_path"]) / "test.json").read_text(encoding="utf-8")
        )
    }

    val_examples = [
        QAExample(**row)
        for row in json.loads(Path(funsd_cfg["val_qa_examples_path"]).read_text(encoding="utf-8"))
    ]
    val_preds_raw = json.loads(
        Path(funsd_cfg["val_qa_predictions_path"]).read_text(encoding="utf-8")
    )
    qa_model = LayoutLMDocQABaseline(model_name=cfg["qa_model"]["layoutlm_model_name"], device="cpu")
    val_dims = {d.document_id: (d.width, d.height) for d in val_docs}
    val_ocr_regions = {d.document_id: build_ocr_regions(val_ocr_map[d.document_id]) for d in val_docs}
    val_ocr_preds = _predict_or_load_fullpage(
        val_examples, val_ocr_regions, val_dims, out_dir / "funsd_val_rapidocr_qa_preds.json", qa_model
    )
    val_ora_preds = [
        QAPrediction(**row) for row in val_preds_raw["layoutlm_docqa__oracle__full_page_oracle"]
    ]
    val_ocr_quality = {d.document_id: val_ocr_map[d.document_id].quality for d in val_docs}
    val_ora_regions = {d.document_id: build_oracle_regions(d) for d in val_docs}
    val_ora_quality = {
        d.document_id: DocumentQualityMetrics(
            width=val_ocr_map[d.document_id].quality.width,
            height=val_ocr_map[d.document_id].quality.height,
            laplacian_variance=val_ocr_map[d.document_id].quality.laplacian_variance,
            mean_intensity=val_ocr_map[d.document_id].quality.mean_intensity,
            contrast_std=val_ocr_map[d.document_id].quality.contrast_std,
            foreground_ratio=val_ocr_map[d.document_id].quality.foreground_ratio,
            ocr_line_count=len(val_ora_regions[d.document_id]),
            mean_ocr_confidence=1.0,
            min_ocr_confidence=1.0,
            low_conf_ratio=0.0,
        )
        for d in val_docs
    }

    # Load unfinetuned NLI and LoRA-adapted NLI verifiers
    base_nli = NLIVerifier(model_name=cfg["lora_nli"]["base_model_name"], device="cpu")
    lora_nli_dir = Path(cfg["output"]["lora_nli_model_dir"])
    lora_nli = NLIVerifier(checkpoint_path=lora_nli_dir, device="cpu")

    # ------------------------------------------------------------------
    # PART A: FUNSD VALIDATION ABLATIONS (PIPE vs STRUCTURED vs LORA-NLI + DEEP UNCERTAINTY)
    # ------------------------------------------------------------------
    print("[Part A] Running FUNSD validation verifier & deep uncertainty ablations (N=651)...")
    val_targets_ocr = _compute_validity_targets(val_examples, val_ocr_preds, anls_thr)
    val_targets_ora = _compute_validity_targets(val_examples, val_ora_preds, anls_thr)
    val_doc_ids = [ex.document_id for ex in val_examples]

    sig_cache_dir = out_dir / "signal_cache"
    df_val_pipe = _extract_or_load_signals(
        sig_cache_dir / "funsd_val_ocr_pipe.csv",
        val_examples, val_ocr_preds, val_ocr_regions, val_ocr_quality, base_nli, False,
    )
    df_val_struct = _extract_or_load_signals(
        sig_cache_dir / "funsd_val_ocr_struct.csv",
        val_examples, val_ocr_preds, val_ocr_regions, val_ocr_quality, base_nli, True,
    )
    df_val_lora = _extract_or_load_signals(
        sig_cache_dir / "funsd_val_ocr_lora.csv",
        val_examples, val_ocr_preds, val_ocr_regions, val_ocr_quality, lora_nli, True,
    )
    df_val_ora_lora = _extract_or_load_signals(
        sig_cache_dir / "funsd_val_ora_lora.csv",
        val_examples, val_ora_preds, val_ora_regions, val_ora_quality, lora_nli, True,
    )
    raw_conf_val_ora = df_val_ora_lora["raw_confidence"].to_numpy(dtype=np.float64)
    val_ora_lora_oof, _ = fit_predict_oof_reliability(
        df_val_ora_lora, val_targets_ora, val_doc_ids, feature_columns=ALL_SIGNAL_COLUMNS, c=float(cal_cfg["logistic_c"])
    )
    pd.DataFrame(
        _summarize_methods(
            val_examples,
            val_ora_preds,
            val_targets_ora,
            {
                "1_base_confidence": raw_conf_val_ora,
                "6_structured_lora_nli_linear": val_ora_lora_oof,
            },
        )
    ).to_csv(out_dir / "funsd_val_oracle_ablation_metrics.csv", index=False)

    raw_conf_val = df_val_lora["raw_confidence"].to_numpy(dtype=np.float64)
    val_temp_oof = _oof_temp_scaling_scores(raw_conf_val, val_targets_ocr, val_doc_ids, n_splits=5)
    val_kamath_oof, _ = fit_predict_oof_reliability(
        df_val_lora, val_targets_ocr, val_doc_ids, feature_columns=KAMATH_COLS, c=float(cal_cfg["logistic_c"])
    )
    val_pipe_oof, _ = fit_predict_oof_reliability(
        df_val_pipe, val_targets_ocr, val_doc_ids, feature_columns=ALL_SIGNAL_COLUMNS, c=float(cal_cfg["logistic_c"])
    )
    val_struct_oof, _ = fit_predict_oof_reliability(
        df_val_struct, val_targets_ocr, val_doc_ids, feature_columns=ALL_SIGNAL_COLUMNS, c=float(cal_cfg["logistic_c"])
    )
    val_lora_oof, _ = fit_predict_oof_reliability(
        df_val_lora, val_targets_ocr, val_doc_ids, feature_columns=ALL_SIGNAL_COLUMNS, c=float(cal_cfg["logistic_c"])
    )
    val_mlp_oof = _oof_neural_scores(df_val_lora, val_targets_ocr, val_doc_ids, 1, cal_cfg, seed)
    val_ens_oof = _oof_neural_scores(
        df_val_lora, val_targets_ocr, val_doc_ids, int(cal_cfg["neural_ensemble_size"]), cal_cfg, seed
    )

    # MC Dropout subset benchmark on RapidOCR validation queries
    mc_limit = min(int(cfg["qa_model"]["mc_dropout_val_limit"]), len(val_examples))
    mc_cache = out_dir / "mc_dropout_val_cache.json"
    if mc_cache.is_file():
        mc_payload = json.loads(mc_cache.read_text(encoding="utf-8"))
        mc_confs = mc_payload["mc_confs"]
        mc_inv_entropies = mc_payload["mc_inv_entropies"]
        mc_agreements = mc_payload["mc_agreements"]
    else:
        mc_confs = []
        mc_inv_entropies = []
        mc_agreements = []
        for ex in val_examples[:mc_limit]:
            w, h = val_dims[ex.document_id]
            ranked = [
                RetrievedRegion(region=r, score=1.0, rank=idx)
                for idx, r in enumerate(val_ocr_regions[ex.document_id], start=1)
            ]
            _, unc = predict_qa_with_mc_dropout(
                qa_model, ex, ranked, w, h, n_passes=int(cfg["qa_model"]["mc_dropout_passes"]), seed=seed
            )
            mc_confs.append(unc.mean_confidence)
            mc_inv_entropies.append(1.0 - unc.entropy)
            mc_agreements.append(unc.answer_agreement)
        mc_cache.write_text(
            json.dumps(
                {
                    "mc_confs": mc_confs,
                    "mc_inv_entropies": mc_inv_entropies,
                    "mc_agreements": mc_agreements,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    mc_subset_rows = _summarize_methods(
        val_examples[:mc_limit],
        val_ocr_preds[:mc_limit],
        val_targets_ocr[:mc_limit],
        {
            "base_confidence": raw_conf_val[:mc_limit],
            "mc_dropout_mean_conf": np.asarray(mc_confs),
            "mc_dropout_agreement": np.asarray(mc_agreements),
            "mc_dropout_inv_entropy": np.asarray(mc_inv_entropies),
            "trustdoc_lora_nli_linear": val_lora_oof[:mc_limit],
            "trustdoc_lora_nli_ensemble": val_ens_oof[:mc_limit],
        },
    )

    val_summary_rows = _summarize_methods(
        val_examples,
        val_ocr_preds,
        val_targets_ocr,
        {
            "1_base_confidence": raw_conf_val,
            "2_temperature_scaling": val_temp_oof,
            "3_kamath_conf_only": val_kamath_oof,
            "4_pipe_unfinetuned_nli": val_pipe_oof,
            "5_structured_unfinetuned_nli": val_struct_oof,
            "6_structured_lora_nli_linear": val_lora_oof,
            "7_structured_lora_nli_mlp": val_mlp_oof,
            "8_structured_lora_nli_ensemble": val_ens_oof,
        },
    )
    pd.DataFrame(val_summary_rows).to_csv(out_dir / "funsd_val_ablation_metrics.csv", index=False)
    pd.DataFrame(mc_subset_rows).to_csv(out_dir / "funsd_val_mc_dropout_metrics.csv", index=False)

    # Fit frozen validation models BEFORE touching FUNSD Test or External OOD datasets
    frozen_pipe = MultiSignalReliabilityEstimator(ALL_SIGNAL_COLUMNS, c=float(cal_cfg["logistic_c"])).fit(
        df_val_pipe, val_targets_ocr
    )
    frozen_lora_lin = MultiSignalReliabilityEstimator(ALL_SIGNAL_COLUMNS, c=float(cal_cfg["logistic_c"])).fit(
        df_val_lora, val_targets_ocr
    )
    frozen_lora_ens = NeuralReliabilityEstimator(
        ALL_SIGNAL_COLUMNS,
        hidden_dim=int(cal_cfg["neural_hidden_dim"]),
        dropout=float(cal_cfg["neural_dropout"]),
        lr=float(cal_cfg["neural_lr"]),
        epochs=int(cal_cfg["neural_epochs"]),
        ensemble_size=int(cal_cfg["neural_ensemble_size"]),
        seed=seed,
    ).fit(df_val_lora, val_targets_ocr)
    val_logits = probabilities_to_logits(np.column_stack([1.0 - raw_conf_val, raw_conf_val]))
    frozen_temp = TemperatureScaler().fit(val_logits, val_targets_ocr)

    # Calibrate Split Conformal Risk Control (CRC) thresholds strictly on validation OOF predictions
    crc_halluc = SplitConformalRiskController(mode="unconditional_hallucination")
    val_is_ans = np.asarray([ex.is_answerable for ex in val_examples], dtype=bool)
    val_halluc_loss = (~val_is_ans).astype(np.float64)
    crc_thresholds: dict[str, dict[float, float]] = {"lora_linear": {}, "lora_ensemble": {}}
    crc_val_rows = []
    for alpha in cal_cfg["conformal_alphas"]:
        a_f = float(alpha)
        res_lin = crc_halluc.calibrate(val_lora_oof, val_halluc_loss, alpha=a_f)
        res_ens = crc_halluc.calibrate(val_ens_oof, val_halluc_loss, alpha=a_f)
        crc_thresholds["lora_linear"][a_f] = res_lin.threshold
        crc_thresholds["lora_ensemble"][a_f] = res_ens.threshold
        crc_val_rows.append(
            {
                "split": "funsd_validation_oof",
                "alpha": a_f,
                "lin_threshold": res_lin.threshold,
                "lin_cal_cov": res_lin.calibration_coverage,
                "ens_threshold": res_ens.threshold,
                "ens_cal_cov": res_ens.calibration_coverage,
            }
        )

    # Persist upgraded estimator v2 cleanly for pipeline integration
    est_path = Path(cfg["output"]["reliability_estimator_path"])
    est_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "estimator": frozen_lora_lin,
            "tau_low": 0.35,
            "tau_high": crc_thresholds["lora_linear"].get(0.03, 0.65),
            "conformal_thresholds": crc_thresholds["lora_linear"],
        },
        est_path,
    )

    # ------------------------------------------------------------------
    # PART B: HELD-OUT FUNSD TEST EVALUATION (LOCKED 50 DOCS, 898 QUERIES)
    # ------------------------------------------------------------------
    print("[Part B] Evaluating frozen models once on FUNSD held-out test (N=898)...")
    test_examples = [
        QAExample(**row)
        for row in json.loads(Path(funsd_cfg["test_examples_path"]).read_text(encoding="utf-8"))
    ]
    test_preds_raw = json.loads(Path(funsd_cfg["test_predictions_path"]).read_text(encoding="utf-8"))
    test_ocr_preds = [QAPrediction(**row) for row in test_preds_raw["layoutlm_docqa__rapidocr__full_page_rapidocr"]]
    test_ora_preds = [QAPrediction(**row) for row in test_preds_raw["layoutlm_docqa__oracle__full_page_oracle"]]

    test_ocr_regions = {d.document_id: build_ocr_regions(test_ocr_map[d.document_id]) for d in test_docs}
    test_ocr_quality = {d.document_id: test_ocr_map[d.document_id].quality for d in test_docs}
    test_ora_regions = {d.document_id: build_oracle_regions(d) for d in test_docs}
    test_ora_quality = {
        d.document_id: DocumentQualityMetrics(
            width=test_ocr_map[d.document_id].quality.width,
            height=test_ocr_map[d.document_id].quality.height,
            laplacian_variance=test_ocr_map[d.document_id].quality.laplacian_variance,
            mean_intensity=test_ocr_map[d.document_id].quality.mean_intensity,
            contrast_std=test_ocr_map[d.document_id].quality.contrast_std,
            foreground_ratio=test_ocr_map[d.document_id].quality.foreground_ratio,
            ocr_line_count=len(test_ora_regions[d.document_id]),
            mean_ocr_confidence=1.0,
            min_ocr_confidence=1.0,
            low_conf_ratio=0.0,
        )
        for d in test_docs
    }

    df_test_pipe = _extract_or_load_signals(
        sig_cache_dir / "funsd_test_ocr_pipe.csv",
        test_examples, test_ocr_preds, test_ocr_regions, test_ocr_quality, base_nli, False,
    )
    df_test_lora = _extract_or_load_signals(
        sig_cache_dir / "funsd_test_ocr_lora.csv",
        test_examples, test_ocr_preds, test_ocr_regions, test_ocr_quality, lora_nli, True,
    )
    df_test_ora_lora = _extract_or_load_signals(
        sig_cache_dir / "funsd_test_ora_lora.csv",
        test_examples, test_ora_preds, test_ora_regions, test_ora_quality, lora_nli, True,
    )

    test_targets_ocr = _compute_validity_targets(test_examples, test_ocr_preds, anls_thr)
    test_targets_ora = _compute_validity_targets(test_examples, test_ora_preds, anls_thr)
    test_raw_ocr = df_test_lora["raw_confidence"].to_numpy(dtype=np.float64)
    test_raw_ora = df_test_ora_lora["raw_confidence"].to_numpy(dtype=np.float64)

    test_scores_ocr = {
        "1_base_confidence": test_raw_ocr,
        "2_temperature_scaling": frozen_temp.predict_proba(
            probabilities_to_logits(np.column_stack([1.0 - test_raw_ocr, test_raw_ocr]))
        )[:, 1],
        "4_pipe_unfinetuned_nli": frozen_pipe.predict_proba(df_test_pipe),
        "6_structured_lora_nli_linear": frozen_lora_lin.predict_proba(df_test_lora),
        "8_structured_lora_nli_ensemble": frozen_lora_ens.predict_proba(df_test_lora),
    }
    test_scores_ora = {
        "1_base_confidence": test_raw_ora,
        "6_structured_lora_nli_linear": frozen_lora_lin.predict_proba(df_test_ora_lora),
        "8_structured_lora_nli_ensemble": frozen_lora_ens.predict_proba(df_test_ora_lora),
    }

    pd.DataFrame(
        _summarize_methods(test_examples, test_ocr_preds, test_targets_ocr, test_scores_ocr)
    ).to_csv(out_dir / "funsd_test_rapidocr_metrics.csv", index=False)
    pd.DataFrame(
        _summarize_methods(test_examples, test_ora_preds, test_targets_ora, test_scores_ora)
    ).to_csv(out_dir / "funsd_test_oracle_metrics.csv", index=False)

    # Track false NLI negative flag reduction on test RapidOCR
    nli_flags_pipe = int((df_test_pipe["nli_support_margin"] < 0.0).sum())
    nli_flags_lora = int((df_test_lora["nli_support_margin"] < 0.0).sum())
    nli_flags_valid_pipe = int(
        ((df_test_pipe["nli_support_margin"] < 0.0) & (test_targets_ocr == 1)).sum()
    )
    nli_flags_valid_lora = int(
        ((df_test_lora["nli_support_margin"] < 0.0) & (test_targets_ocr == 1)).sum()
    )

    # Paired bootstrap & McNemar significance tests on FUNSD Test RapidOCR (Brier & @0.5 threshold)
    brier_base = (test_scores_ocr["1_base_confidence"] - test_targets_ocr) ** 2
    brier_pipe = (test_scores_ocr["4_pipe_unfinetuned_nli"] - test_targets_ocr) ** 2
    brier_lora = (test_scores_ocr["6_structured_lora_nli_linear"] - test_targets_ocr) ** 2
    brier_ens = (test_scores_ocr["8_structured_lora_nli_ensemble"] - test_targets_ocr) ** 2

    sig_stats = {
        "brier_lora_vs_base": paired_bootstrap_ci(
            brier_base, brier_lora, n_resamples=int(cal_cfg["bootstrap_resamples"]), seed=seed
        ),
        "brier_lora_vs_pipe": paired_bootstrap_ci(
            brier_pipe, brier_lora, n_resamples=int(cal_cfg["bootstrap_resamples"]), seed=seed
        ),
        "brier_ens_vs_pipe": paired_bootstrap_ci(
            brier_pipe, brier_ens, n_resamples=int(cal_cfg["bootstrap_resamples"]), seed=seed
        ),
        "mcnemar_lora_vs_base_at_0.5": mcnemar_test(
            (test_scores_ocr["1_base_confidence"] >= 0.5) == (test_targets_ocr == 1),
            (test_scores_ocr["6_structured_lora_nli_linear"] >= 0.5) == (test_targets_ocr == 1),
        ),
        "mcnemar_lora_vs_pipe_at_0.5": mcnemar_test(
            (test_scores_ocr["4_pipe_unfinetuned_nli"] >= 0.5) == (test_targets_ocr == 1),
            (test_scores_ocr["6_structured_lora_nli_linear"] >= 0.5) == (test_targets_ocr == 1),
        ),
        "nli_negative_flags": {
            "pipe_total": nli_flags_pipe,
            "lora_total": nli_flags_lora,
            "pipe_on_valid_answers": nli_flags_valid_pipe,
            "lora_on_valid_answers": nli_flags_valid_lora,
        },
    }

    # ------------------------------------------------------------------
    # PART C: ZERO-SHOT OOD TRANSFER -> CORD (N=520) & DOCVQA (N=308)
    # ------------------------------------------------------------------
    print("[Part C] Evaluating ZERO-SHOT OOD transfer to CORD & DocVQA...")
    conformal_audit_rows = []
    test_is_ans = np.asarray([ex.is_answerable for ex in test_examples], dtype=bool)
    for alpha in cal_cfg["conformal_alphas"]:
        a_f = float(alpha)
        for model_key, s_arr in (
            ("lora_linear", test_scores_ocr["6_structured_lora_nli_linear"]),
            ("lora_ensemble", test_scores_ocr["8_structured_lora_nli_ensemble"]),
        ):
            res = evaluate_conformal_threshold(
                s_arr, test_targets_ocr == 1, test_is_ans, crc_thresholds[model_key][a_f]
            )
            res.update({"dataset": "funsd_test_rapidocr", "model": model_key, "alpha": a_f})
            conformal_audit_rows.append(res)

    ood_summary: dict[str, Any] = {}
    for ood_name, split_dir in (
        ("cord_ood", Path(cfg["external_ood"]["cord_dir"])),
        ("docvqa_ood", Path(cfg["external_ood"]["docvqa_dir"])),
    ):
        ex_ood, ora_reg, ora_qual, ocr_reg, ocr_qual, dims = _load_external_split(split_dir)
        for track_name, regs, quals in (
            ("oracle", ora_reg, ora_qual),
            ("rapidocr", ocr_reg, ocr_qual),
        ):
            cache_file = out_dir / f"{ood_name}_{track_name}_qa_preds.json"
            preds = _predict_or_load_fullpage(ex_ood, regs, dims, cache_file, qa_model)
            targets = _compute_validity_targets(ex_ood, preds, anls_thr)
            is_ans_mask = np.asarray([e.is_answerable for e in ex_ood], dtype=bool)

            tag = f"{ood_name}_{track_name}"
            df_pipe_ood = _extract_or_load_signals(
                sig_cache_dir / f"{tag}_pipe.csv", ex_ood, preds, regs, quals, base_nli, False
            )
            df_lora_ood = _extract_or_load_signals(
                sig_cache_dir / f"{tag}_lora.csv", ex_ood, preds, regs, quals, lora_nli, True
            )
            raw_ood = df_lora_ood["raw_confidence"].to_numpy(dtype=np.float64)
            scores_map = {
                "1_base_confidence": raw_ood,
                "2_funsd_temp_scaled": frozen_temp.predict_proba(
                    probabilities_to_logits(np.column_stack([1.0 - raw_ood, raw_ood]))
                )[:, 1],
                "4_pipe_unfinetuned_nli": frozen_pipe.predict_proba(df_pipe_ood),
                "6_structured_lora_nli_linear": frozen_lora_lin.predict_proba(df_lora_ood),
                "8_structured_lora_nli_ensemble": frozen_lora_ens.predict_proba(df_lora_ood),
            }
            rows = _summarize_methods(ex_ood, preds, targets, scores_map)
            pd.DataFrame(rows).to_csv(out_dir / f"{tag}_metrics.csv", index=False)

            ans_only = targets[is_ans_mask]
            raw_unans_rate = float(
                np.mean([bool(p.predicted_answer.strip()) for e, p in zip(ex_ood, preds, strict=True) if not e.is_answerable])
            )
            ood_summary[tag] = {
                "n_docs": len(dims),
                "n_queries": len(ex_ood),
                "n_answerable": int(is_ans_mask.sum()),
                "n_unanswerable": int((~is_ans_mask).sum()),
                "base_valid_on_answerable": float(np.mean(ans_only)) if len(ans_only) else 0.0,
                "base_raw_unans_hallucination_rate": raw_unans_rate,
                "methods": {r["method"]: r for r in rows},
            }

            if track_name == "rapidocr":
                for alpha in cal_cfg["conformal_alphas"]:
                    a_f = float(alpha)
                    for model_key, s_arr in (
                        ("lora_linear", scores_map["6_structured_lora_nli_linear"]),
                        ("lora_ensemble", scores_map["8_structured_lora_nli_ensemble"]),
                    ):
                        res = evaluate_conformal_threshold(
                            s_arr, targets == 1, is_ans_mask, crc_thresholds[model_key][a_f]
                        )
                        res.update({"dataset": tag, "model": model_key, "alpha": a_f})
                        conformal_audit_rows.append(res)

    pd.DataFrame(conformal_audit_rows).to_csv(out_dir / "conformal_risk_audit.csv", index=False)
    report = {
        "validation_summary": val_summary_rows,
        "mc_dropout_subset": mc_subset_rows,
        "conformal_validation_calibration": crc_val_rows,
        "significance_tests_funsd_test_rapidocr": sig_stats,
        "ood_transfer_summary": ood_summary,
    }
    (out_dir / "summary_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Completed TRUSTDOC-CONFORMAL-OOD-001! Saved artifacts to", out_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run LoRA-NLI, deep uncertainty, CRC, and OOD experiments")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    main(args.config)
