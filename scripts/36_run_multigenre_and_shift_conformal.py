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
    WeightedConformalRiskController,
    evaluate_conformal_threshold,
    evaluate_qa_reliability,
    fit_predict_oof_reliability,
)
from trustdoc.datasets.funsd import FUNSDDataset
from trustdoc.evaluation.statistics import paired_bootstrap_ci
from trustdoc.qa import anls_score
from trustdoc.retrieval import build_ocr_regions
from trustdoc.schemas import (
    DocumentQualityMetrics,
    DocumentRegion,
    OCRDocumentResult,
    QAExample,
    QAPrediction,
)
from trustdoc.verification import NLIVerifier, extract_verification_signals_batch

DEFAULT_CONFIG = Path("configs/experiments/multigenre_lora_and_shift_conformal.yaml")


def _load_external_ocr_split(
    split_dir: Path,
) -> tuple[list[QAExample], dict[str, list[DocumentRegion]], dict[str, DocumentQualityMetrics]]:
    examples = [
        QAExample(**row)
        for row in json.loads((split_dir / "qa_examples.json").read_text(encoding="utf-8"))
    ]
    ocr_raw = json.loads((split_dir / "test_ocr.json").read_text(encoding="utf-8"))
    ocr_regions: dict[str, list[DocumentRegion]] = {}
    ocr_quality: dict[str, DocumentQualityMetrics] = {}
    for item in ocr_raw:
        ocr_doc = OCRDocumentResult(**item)
        ocr_regions[ocr_doc.document_id] = build_ocr_regions(ocr_doc)
        ocr_quality[ocr_doc.document_id] = ocr_doc.quality
    return examples, ocr_regions, ocr_quality


def _targets(examples: list[QAExample], preds: list[QAPrediction], thr: float) -> np.ndarray:
    by_id = {p.example_id: p for p in preds}
    return np.asarray(
        [
            1
            if ex.is_answerable
            and anls_score(by_id[ex.example_id].predicted_answer, ex.answers) >= thr
            else 0
            for ex in examples
        ],
        dtype=np.int64,
    )


def _extract_or_load(
    cache_csv: Path,
    examples: list[QAExample],
    preds: list[QAPrediction],
    regions_by_doc: dict[str, list[DocumentRegion]],
    quality_by_doc: dict[str, DocumentQualityMetrics],
    nli: NLIVerifier,
) -> pd.DataFrame:
    if cache_csv.is_file():
        return pd.read_csv(cache_csv)
    df, _ = extract_verification_signals_batch(
        examples, preds, regions_by_doc, quality_by_doc, nli, structured_premise=True
    )
    cache_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache_csv, index=False)
    return df


def _oof_residual_ensemble(
    df: pd.DataFrame,
    targets: np.ndarray,
    doc_ids: list[str],
    cal_cfg: dict[str, Any],
    seed: int,
) -> np.ndarray:
    from sklearn.model_selection import GroupKFold

    groups = np.asarray(doc_ids)
    gkf = GroupKFold(n_splits=min(int(cal_cfg["n_splits"]), len(np.unique(groups))))
    oof = np.zeros(len(df), dtype=np.float64)
    for tr, va in gkf.split(df, targets, groups=groups):
        est = NeuralReliabilityEstimator(
            feature_columns=ALL_SIGNAL_COLUMNS,
            hidden_dim=int(cal_cfg["neural_hidden_dim"]),
            dropout=float(cal_cfg["neural_dropout"]),
            lr=float(cal_cfg["neural_lr"]),
            epochs=int(cal_cfg["neural_epochs"]),
            ensemble_size=int(cal_cfg["neural_ensemble_size"]),
            label_smoothing=0.03,
            seed=seed,
        ).fit(df.iloc[tr], targets[tr])
        oof[va] = est.predict_proba(df.iloc[va])
    return np.clip(oof, 0.0, 1.0)


def _summarize(
    examples: list[QAExample],
    preds: list[QAPrediction],
    targets: np.ndarray,
    scores_map: dict[str, np.ndarray],
) -> pd.DataFrame:
    rows = []
    for method, scores in scores_map.items():
        row = evaluate_qa_reliability(
            examples, preds, scores, targets, target_coverages=(0.3, 0.5, 0.7)
        )
        row["method"] = method
        rows.append(row)
    return pd.DataFrame(rows)


def main(config_path: Path = DEFAULT_CONFIG) -> None:
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    cal_cfg = cfg["calibration"]
    anls_thr = float(cal_cfg["anls_correct_threshold"])
    prior_dir = Path(cfg["output"]["prior_conformal_dir"])
    prior_sig = prior_dir / "signal_cache"
    out_dir = Path(cfg["output"]["directory"])
    out_dir.mkdir(parents=True, exist_ok=True)
    sig_dir = out_dir / "signal_cache"

    funsd_cfg = cfg["funsd"]
    splits = json.loads(Path(funsd_cfg["split_config"]).read_text(encoding="utf-8"))
    train_ds = FUNSDDataset(Path(funsd_cfg["raw_path"]), split="train")
    test_ds = FUNSDDataset(Path(funsd_cfg["raw_path"]), split="test")
    val_docs = [d for d in [train_ds[i] for i in range(len(train_ds))] if d.document_id in set(splits["validation"])]
    test_docs = [d for d in [test_ds[i] for i in range(len(test_ds))] if d.document_id in set(splits["test"])]

    val_ocr_map = {
        item["document_id"]: OCRDocumentResult(**item)
        for item in json.loads((Path(funsd_cfg["ocr_cache_path"]) / "validation.json").read_text(encoding="utf-8"))
    }
    test_ocr_map = {
        item["document_id"]: OCRDocumentResult(**item)
        for item in json.loads((Path(funsd_cfg["ocr_cache_path"]) / "test.json").read_text(encoding="utf-8"))
    }

    val_examples = [
        QAExample(**row)
        for row in json.loads(Path(funsd_cfg["val_qa_examples_path"]).read_text(encoding="utf-8"))
    ]
    test_examples = [
        QAExample(**row)
        for row in json.loads(Path(funsd_cfg["test_examples_path"]).read_text(encoding="utf-8"))
    ]
    val_preds = [
        QAPrediction(**row)
        for row in json.loads((prior_dir / "funsd_val_rapidocr_qa_preds.json").read_text(encoding="utf-8"))
    ]
    test_preds_raw = json.loads(Path(funsd_cfg["test_predictions_path"]).read_text(encoding="utf-8"))
    test_preds = [
        QAPrediction(**row)
        for row in test_preds_raw["layoutlm_docqa__rapidocr__full_page_rapidocr"]
    ]

    val_ocr_regions = {d.document_id: build_ocr_regions(val_ocr_map[d.document_id]) for d in val_docs}
    val_ocr_quality = {d.document_id: val_ocr_map[d.document_id].quality for d in val_docs}
    test_ocr_regions = {d.document_id: build_ocr_regions(test_ocr_map[d.document_id]) for d in test_docs}
    test_ocr_quality = {d.document_id: test_ocr_map[d.document_id].quality for d in test_docs}

    cord_ex, cord_reg, cord_qual = _load_external_ocr_split(Path(cfg["external_ood_test"]["cord_dir"]))
    cord_preds = [
        QAPrediction(**row)
        for row in json.loads((prior_dir / "cord_ood_rapidocr_qa_preds.json").read_text(encoding="utf-8"))
    ]

    docvqa_ex, docvqa_reg, docvqa_qual = _load_external_ocr_split(Path(cfg["external_ood_test"]["docvqa_dir"]))
    docvqa_preds = [
        QAPrediction(**row)
        for row in json.loads((prior_dir / "docvqa_ood_rapidocr_qa_preds.json").read_text(encoding="utf-8"))
    ]

    # Multi-genre LoRA-NLI signal extraction
    mg_nli = NLIVerifier(checkpoint_path=Path(cfg["lora_nli"]["multigenre_checkpoint_dir"]), device="cpu")
    df_val_mg = _extract_or_load(
        sig_dir / "funsd_val_ocr_mg.csv", val_examples, val_preds, val_ocr_regions, val_ocr_quality, mg_nli
    )
    df_test_mg = _extract_or_load(
        sig_dir / "funsd_test_ocr_mg.csv", test_examples, test_preds, test_ocr_regions, test_ocr_quality, mg_nli
    )
    df_cord_mg = _extract_or_load(
        sig_dir / "cord_ood_ocr_mg.csv", cord_ex, cord_preds, cord_reg, cord_qual, mg_nli
    )
    df_doc_mg = _extract_or_load(
        sig_dir / "docvqa_ood_ocr_mg.csv", docvqa_ex, docvqa_preds, docvqa_reg, docvqa_qual, mg_nli
    )

    # Load prior Pipe-NLI and FUNSD-Only LoRA-NLI signals for controlled comparison
    df_val_pipe = pd.read_csv(prior_sig / "funsd_val_ocr_pipe.csv")
    df_val_funsd = pd.read_csv(prior_sig / "funsd_val_ocr_lora.csv")
    df_test_pipe = pd.read_csv(prior_sig / "funsd_test_ocr_pipe.csv")
    df_test_funsd = pd.read_csv(prior_sig / "funsd_test_ocr_lora.csv")
    df_cord_pipe = pd.read_csv(prior_sig / "cord_ood_rapidocr_pipe.csv")
    df_cord_funsd = pd.read_csv(prior_sig / "cord_ood_rapidocr_lora.csv")
    df_doc_pipe = pd.read_csv(prior_sig / "docvqa_ood_rapidocr_pipe.csv")
    df_doc_funsd = pd.read_csv(prior_sig / "docvqa_ood_rapidocr_lora.csv")

    y_val = _targets(val_examples, val_preds, anls_thr)
    y_test = _targets(test_examples, test_preds, anls_thr)
    y_cord = _targets(cord_ex, cord_preds, anls_thr)
    y_doc = _targets(docvqa_ex, docvqa_preds, anls_thr)
    val_doc_ids = [ex.document_id for ex in val_examples]

    # Validation OOF
    val_pipe_oof, _ = fit_predict_oof_reliability(df_val_pipe, y_val, val_doc_ids, feature_columns=ALL_SIGNAL_COLUMNS, c=float(cal_cfg["logistic_c"]))
    val_funsd_oof, _ = fit_predict_oof_reliability(df_val_funsd, y_val, val_doc_ids, feature_columns=ALL_SIGNAL_COLUMNS, c=float(cal_cfg["logistic_c"]))
    val_mg_oof, _ = fit_predict_oof_reliability(df_val_mg, y_val, val_doc_ids, feature_columns=ALL_SIGNAL_COLUMNS, c=float(cal_cfg["logistic_c"]))
    val_mg_ens_oof = _oof_residual_ensemble(df_val_mg, y_val, val_doc_ids, cal_cfg, seed)

    val_df = _summarize(
        val_examples,
        val_preds,
        y_val,
        {
            "1_base_confidence": df_val_mg["raw_confidence"].to_numpy(dtype=np.float64),
            "4_pipe_unfinetuned_nli": val_pipe_oof,
            "6_funsd_lora_nli_linear": val_funsd_oof,
            "9_multigenre_lora_nli_linear": val_mg_oof,
            "10_multigenre_lora_nli_res_ens": val_mg_ens_oof,
        },
    )
    val_df.to_csv(out_dir / "funsd_val_multigenre_metrics.csv", index=False)

    # Fit frozen estimators strictly on FUNSD validation (0 target test/OOD data used in fitting!)
    est_pipe = MultiSignalReliabilityEstimator(ALL_SIGNAL_COLUMNS, c=float(cal_cfg["logistic_c"])).fit(df_val_pipe, y_val)
    est_funsd = MultiSignalReliabilityEstimator(ALL_SIGNAL_COLUMNS, c=float(cal_cfg["logistic_c"])).fit(df_val_funsd, y_val)
    est_mg = MultiSignalReliabilityEstimator(ALL_SIGNAL_COLUMNS, c=float(cal_cfg["logistic_c"])).fit(df_val_mg, y_val)
    est_mg_ens = NeuralReliabilityEstimator(
        feature_columns=ALL_SIGNAL_COLUMNS,
        hidden_dim=int(cal_cfg["neural_hidden_dim"]),
        dropout=float(cal_cfg["neural_dropout"]),
        lr=float(cal_cfg["neural_lr"]),
        epochs=int(cal_cfg["neural_epochs"]),
        ensemble_size=int(cal_cfg["neural_ensemble_size"]),
        label_smoothing=0.03,
        seed=seed,
    ).fit(df_val_mg, y_val)
    crc_mg_thresholds: dict[float, float] = {}
    crc_tmp = SplitConformalRiskController(mode="unconditional_hallucination")
    val_unans_tmp = np.asarray([0.0 if ex.is_answerable else 1.0 for ex in val_examples], dtype=np.float64)
    for alpha in [float(a) for a in cal_cfg["conformal_alphas"]]:
        crc_mg_thresholds[alpha] = crc_tmp.calibrate(val_mg_oof, val_unans_tmp, alpha=alpha).threshold

    est_out = Path(cfg["output"]["reliability_estimator_path"])
    est_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "estimator": est_mg,
            "tau_low": 0.35,
            "tau_high": max(0.65, float(crc_mg_thresholds.get(0.01, 0.65))),
            "conformal_thresholds": crc_mg_thresholds,
        },
        est_out,
    )

    datasets_eval = [
        ("funsd_test_rapidocr", test_examples, test_preds, y_test, df_test_pipe, df_test_funsd, df_test_mg),
        ("cord_ood_rapidocr", cord_ex, cord_preds, y_cord, df_cord_pipe, df_cord_funsd, df_cord_mg),
        ("docvqa_ood_rapidocr", docvqa_ex, docvqa_preds, y_doc, df_doc_pipe, df_doc_funsd, df_doc_mg),
    ]

    summary_payload: dict[str, Any] = {
        "funsd_val_oof": val_df.to_dict(orient="records"),
        "benchmarks": {},
        "conformal_comparison": [],
        "significance": {},
    }

    x_val_mg = df_val_mg[list(ALL_SIGNAL_COLUMNS)].to_numpy(dtype=np.float64)
    val_unans_loss = np.asarray([0.0 if ex.is_answerable else 1.0 for ex in val_examples], dtype=np.float64)
    crc = SplitConformalRiskController(mode="unconditional_hallucination")
    wcrc = WeightedConformalRiskController(max_weight=5.0, min_weight=0.2)

    for bname, exs, preds, y_arr, df_p, df_f, df_m in datasets_eval:
        sc_base = df_m["raw_confidence"].to_numpy(dtype=np.float64)
        sc_pipe = est_pipe.predict_proba(df_p)
        sc_funsd = est_funsd.predict_proba(df_f)
        sc_mg = est_mg.predict_proba(df_m)
        sc_mg_ens = est_mg_ens.predict_proba(df_m)

        bdf = _summarize(
            exs,
            preds,
            y_arr,
            {
                "1_base_confidence": sc_base,
                "4_pipe_unfinetuned_nli": sc_pipe,
                "6_funsd_lora_nli_linear": sc_funsd,
                "9_multigenre_lora_nli_linear": sc_mg,
                "10_multigenre_lora_nli_res_ens": sc_mg_ens,
            },
        )
        bdf.to_csv(out_dir / f"{bname}_metrics.csv", index=False)
        summary_payload["benchmarks"][bname] = bdf.to_dict(orient="records")

        # Paired significance tests (Multi-Genre vs Base & vs FUNSD-Only LoRA-NLI)
        brier_base = (sc_base - y_arr) ** 2
        brier_pipe = (sc_pipe - y_arr) ** 2
        brier_funsd = (sc_funsd - y_arr) ** 2
        brier_mg = (sc_mg - y_arr) ** 2
        valid_mask = y_arr == 1
        summary_payload["significance"][bname] = {
            "brier_mg_vs_base": paired_bootstrap_ci(
                brier_base, brier_mg, n_resamples=int(cal_cfg["bootstrap_resamples"]), seed=seed
            ),
            "brier_mg_vs_pipe": paired_bootstrap_ci(
                brier_pipe, brier_mg, n_resamples=int(cal_cfg["bootstrap_resamples"]), seed=seed
            ),
            "brier_mg_vs_funsd_lora": paired_bootstrap_ci(
                brier_funsd, brier_mg, n_resamples=int(cal_cfg["bootstrap_resamples"]), seed=seed
            ),
            "nli_negative_flags_on_valid": {
                "pipe": int((df_p["nli_support_margin"].to_numpy()[valid_mask] < 0.0).sum()),
                "funsd_lora": int((df_f["nli_support_margin"].to_numpy()[valid_mask] < 0.0).sum()),
                "multigenre_lora": int((df_m["nli_support_margin"].to_numpy()[valid_mask] < 0.0).sum()),
            },
        }

        # Standard Split CRC vs Covariate-Shift Weighted Split CRC
        is_ans = np.asarray([ex.is_answerable for ex in exs], dtype=bool)
        is_valid = y_arr == 1
        x_tgt_mg = df_m[list(ALL_SIGNAL_COLUMNS)].to_numpy(dtype=np.float64)

        for alpha in [float(a) for a in cal_cfg["conformal_alphas"]]:
            for model_label, cal_sc, eval_sc in (
                ("mg_linear", val_mg_oof, sc_mg),
                ("mg_res_ensemble", val_mg_ens_oof, sc_mg_ens),
            ):
                std_res = crc.calibrate(cal_sc, val_unans_loss, alpha=alpha)
                std_audit = evaluate_conformal_threshold(eval_sc, is_valid, is_ans, std_res.threshold)
                std_audit.update({"dataset": bname, "model": model_label, "conformal_mode": "standard_split_crc", "alpha": alpha})
                summary_payload["conformal_comparison"].append(std_audit)

                w_res = wcrc.calibrate_under_shift(cal_sc, val_unans_loss, x_val_mg, x_tgt_mg, alpha=alpha)
                w_audit = evaluate_conformal_threshold(eval_sc, is_valid, is_ans, w_res.threshold)
                w_audit.update({"dataset": bname, "model": model_label, "conformal_mode": "weighted_shift_crc", "alpha": alpha})
                summary_payload["conformal_comparison"].append(w_audit)

    pd.DataFrame(summary_payload["conformal_comparison"]).to_csv(
        out_dir / "conformal_standard_vs_weighted.csv", index=False
    )
    (out_dir / "summary_report.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    print("\n=== FUNSD VAL (OOF N=651) ===")
    print(val_df[["method", "reliability_ece", "reliability_brier", "selective_aurc", "answerable_detection_auroc", "risk_at_cov_30", "unsupported_at_cov_50"]].to_string(index=False))
    for bname, rows in summary_payload["benchmarks"].items():
        print(f"\n=== {bname.upper()} ===")
        print(pd.DataFrame(rows)[["method", "reliability_ece", "reliability_brier", "selective_aurc", "answerable_detection_auroc", "risk_at_cov_30", "unsupported_at_cov_30", "unsupported_at_cov_50"]].to_string(index=False))
    print("\n=== STANDARD vs SHIFT-WEIGHTED CONFORMAL (alpha=0.05) ===")
    cdf = pd.DataFrame(summary_payload["conformal_comparison"])
    print(cdf[cdf["alpha"] == 0.05][["dataset", "model", "conformal_mode", "threshold", "coverage", "valid_precision", "uncond_hallucination_rate"]].to_string(index=False))
    print("\n=== SIGNIFICANCE & VALID NLI FALSE NEGATIVES ===")
    print(json.dumps(summary_payload["significance"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate multi-genre LoRA-NLI & shift-aware CRC")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    main(args.config)
