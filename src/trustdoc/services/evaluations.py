import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from trustdoc.qa import anls_score
from trustdoc.schemas.api import ExperimentOverviewResponse
from trustdoc.schemas.qa import QAExample


def _sanitize_record(row: dict[str, Any]) -> dict[str, Any]:
    cleaned: dict[str, Any] = {}
    for key, value in row.items():
        if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
            cleaned[key] = None
        else:
            cleaned[key] = value
    return cleaned


def _read_csv_records(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    df = pd.read_csv(path)
    return [_sanitize_record(row) for row in df.to_dict(orient="records")]


def _read_json(path: Path, default: Any) -> Any:
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


class EvaluationService:
    """Loads executed TrustDoc validation and held-out test experiment artifacts."""

    def __init__(self, experiments_root: Path = Path("artifacts/experiments")):
        self.experiments_root = experiments_root

    def _compute_risk_coverage_curves(self, track_name: str) -> dict[str, list[dict[str, float]]]:
        final_dir = self.experiments_root / "FUNSD-FINAL-TEST-001"
        examples_path = final_dir / "funsd_test_qa_examples.json"
        decisions_path = final_dir / track_name / "decisions_test.json"
        if not examples_path.is_file() or not decisions_path.is_file():
            return {}

        examples = [
            QAExample(**item) for item in json.loads(examples_path.read_text(encoding="utf-8"))
        ]
        ex_by_id = {ex.example_id: ex for ex in examples}
        decisions = json.loads(decisions_path.read_text(encoding="utf-8"))

        correctness = np.asarray(
            [
                1.0
                if (
                    ex_by_id[d["example_id"]].is_answerable
                    and anls_score(d["predicted_answer"], ex_by_id[d["example_id"]].answers) >= 0.5
                )
                else 0.0
                for d in decisions
            ],
            dtype=np.float64,
        )
        raw_scores = np.asarray([float(d["raw_confidence"]) for d in decisions], dtype=np.float64)
        trust_scores = np.asarray(
            [float(d["reliability_score"]) for d in decisions], dtype=np.float64
        )
        unans_mask = np.asarray(
            [0.0 if ex_by_id[d["example_id"]].is_answerable else 1.0 for d in decisions],
            dtype=np.float64,
        )

        coverages = [round(c, 2) for c in np.linspace(0.05, 1.0, 20)]
        curves: dict[str, list[dict[str, float]]] = {}
        n = len(decisions)

        for label, sc in (("base_confidence", raw_scores), ("trustdoc_multi_signal", trust_scores)):
            order = np.argsort(-sc, kind="mergesort")
            sorted_err = 1.0 - correctness[order]
            sorted_unans = unans_mask[order]
            points: list[dict[str, float]] = []
            for cov in coverages:
                k = max(1, min(n, round(cov * n)))
                risk = float(np.mean(sorted_err[:k]))
                unsupp = float(np.sum(sorted_unans[:k]) / max(1.0, np.sum(unans_mask)))
                points.append(
                    {
                        "coverage": cov,
                        "selective_risk": round(risk, 4),
                        "unsupported_rate": round(unsupp, 4),
                    }
                )
            curves[label] = points
        return curves

    def get_overview(self) -> ExperimentOverviewResponse:
        final_dir = self.experiments_root / "FUNSD-FINAL-TEST-001"
        val_verif_dir = self.experiments_root / "TRUSTDOC-VERIFICATION-SELECTIVE-001"

        ocr_val = _read_json(self.experiments_root / "FUNSD-OCR-001" / "results.json", {})
        ocr_test = _read_json(final_dir / "ocr_test_summary.json", {})
        ocr_benchmarks: list[dict[str, Any]] = []
        if "splits" in ocr_val:
            for split_name, metrics in ocr_val["splits"].items():
                ocr_benchmarks.append({"split": split_name, **metrics})
        if ocr_test:
            ocr_benchmarks.append({"split": "test_locked", **ocr_test})

        entity_validation = _read_csv_records(
            self.experiments_root / "FUNSD-MODALITY-ABLATIONS" / "modality_comparison.csv"
        )
        if not entity_validation:
            for exp_id in (
                "FUNSD-SPATIAL-MLP-001",
                "FUNSD-TEXT-ONLY-DISTILBERT-001",
                "FUNSD-LAYOUTLMV3-NOIMG-001",
                "FUNSD-LAYOUTLMV3-ORACLE-001",
                "FUNSD-LAYOUTLMV3-OCR-001",
            ):
                res = _read_json(self.experiments_root / exp_id / "results.json", None)
                if res:
                    entity_validation.append(
                        {
                            "experiment_id": res["experiment_id"],
                            "model": res["model"],
                            "parameters": res["parameters"],
                            "accuracy": res["classification"]["accuracy"],
                            "macro_f1": res["classification"]["macro_f1"],
                            "ece_10_bins": res["reliability"]["ece_10_bins"],
                            "aurc": res["reliability"]["aurc"],
                            "high_conf_errors": res["reliability"]["high_confidence_errors"],
                        }
                    )

        final_results = _read_json(final_dir / "results.json", {})
        ood_dir = self.experiments_root / "TRUSTDOC-CONFORMAL-OOD-001"
        mg_ood_dir = self.experiments_root / "TRUSTDOC-MULTIGENRE-OOD-001"

        return ExperimentOverviewResponse(
            generated_from=str(self.experiments_root),
            ocr_benchmarks=ocr_benchmarks,
            entity_validation=entity_validation,
            entity_held_out_test=_read_csv_records(final_dir / "entity_test_comparison.csv"),
            qa_validation=_read_csv_records(
                self.experiments_root / "FUNSD-RETRIEVAL-QA-001" / "qa_comparison.csv"
            ),
            qa_held_out_test=_read_csv_records(final_dir / "qa_test_comparison.csv"),
            selective_validation_oracle=_read_csv_records(
                val_verif_dir / "layoutlm_full_page_oracle" / "reliability_comparison.csv"
            ),
            selective_validation_rapidocr=_read_csv_records(
                val_verif_dir / "layoutlm_full_page_rapidocr" / "reliability_comparison.csv"
            ),
            selective_test_oracle=_read_csv_records(
                final_dir / "layoutlm_full_page_oracle" / "reliability_test_comparison.csv"
            ),
            selective_test_rapidocr=_read_csv_records(
                final_dir / "layoutlm_full_page_rapidocr" / "reliability_test_comparison.csv"
            ),
            risk_coverage_curves_test_rapidocr=self._compute_risk_coverage_curves(
                "layoutlm_full_page_rapidocr"
            ),
            risk_coverage_curves_test_oracle=self._compute_risk_coverage_curves(
                "layoutlm_full_page_oracle"
            ),
            policy_3way_test_oracle=final_results.get("oracle_selective_meta", {}).get(
                "policy_3way", {}
            ),
            policy_3way_test_rapidocr=final_results.get("rapidocr_selective_meta", {}).get(
                "policy_3way", {}
            ),
            lora_efficiency=_read_csv_records(
                self.experiments_root / "FUNSD-EFFICIENCY-LORA-001" / "lora_comparison.csv"
            ),
            degradation_benchmark=_read_csv_records(
                val_verif_dir / "synthetic_degradation_benchmark.csv"
            ),
            error_analysis_summary=_read_json(final_dir / "error_analysis_summary.json", {}),
            conformal_risk_audit=_read_csv_records(ood_dir / "conformal_risk_audit.csv"),
            ood_transfer_metrics={
                "cord_ood_rapidocr": _read_csv_records(
                    mg_ood_dir / "cord_ood_rapidocr_metrics.csv"
                    if (mg_ood_dir / "cord_ood_rapidocr_metrics.csv").is_file()
                    else ood_dir / "cord_ood_rapidocr_metrics.csv"
                ),
                "cord_ood_oracle": _read_csv_records(ood_dir / "cord_ood_oracle_metrics.csv"),
                "docvqa_ood_rapidocr": _read_csv_records(
                    mg_ood_dir / "docvqa_ood_rapidocr_metrics.csv"
                    if (mg_ood_dir / "docvqa_ood_rapidocr_metrics.csv").is_file()
                    else ood_dir / "docvqa_ood_rapidocr_metrics.csv"
                ),
                "docvqa_ood_oracle": _read_csv_records(ood_dir / "docvqa_ood_oracle_metrics.csv"),
            },
        )
