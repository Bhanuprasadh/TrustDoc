import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from trustdoc.core import (
    ALL_SIGNAL_COLUMNS,
    MultiSignalReliabilityEstimator,
    NeuralReliabilityEstimator,
)
from trustdoc.qa import anls_score
from trustdoc.schemas import QAExample, QAPrediction

EXP_DIR = Path("artifacts/experiments/TRUSTDOC-CONFORMAL-OOD-001")
FIG_DIR = Path("research/paper/figures")


def _compute_rc_curve(
    scores: np.ndarray,
    correctness: np.ndarray,
    coverages: np.ndarray,
) -> np.ndarray:
    order = np.argsort(-scores, kind="mergesort")
    sorted_err = 1.0 - correctness[order]
    n = len(scores)
    risks = []
    for cov in coverages:
        k = max(1, min(n, round(float(cov) * n)))
        risks.append(float(np.mean(sorted_err[:k])))
    return np.asarray(risks)


def _load_targets(examples_path: Path, preds_path: Path, pred_key: str | None = None) -> np.ndarray:
    examples = [QAExample(**r) for r in json.loads(examples_path.read_text(encoding="utf-8"))]
    raw = json.loads(preds_path.read_text(encoding="utf-8"))
    preds = [QAPrediction(**r) for r in (raw[pred_key] if pred_key else raw)]
    by_id = {p.example_id: p for p in preds}
    return np.asarray(
        [
            1.0
            if (ex.is_answerable and anls_score(by_id[ex.example_id].predicted_answer, ex.answers) >= 0.5)
            else 0.0
            for ex in examples
        ],
        dtype=np.float64,
    )


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    sig_dir = EXP_DIR / "signal_cache"
    df_val_lora = pd.read_csv(sig_dir / "funsd_val_ocr_lora.csv")
    val_y = _load_targets(
        Path("artifacts/experiments/FUNSD-RETRIEVAL-QA-001/funsd_val_qa_examples.json"),
        EXP_DIR / "funsd_val_rapidocr_qa_preds.json",
    )
    df_val_pipe = pd.read_csv(sig_dir / "funsd_val_ocr_pipe.csv")
    est_pipe = MultiSignalReliabilityEstimator(ALL_SIGNAL_COLUMNS, c=1.0).fit(df_val_pipe, val_y)
    est_lora = MultiSignalReliabilityEstimator(ALL_SIGNAL_COLUMNS, c=1.0).fit(df_val_lora, val_y)
    est_ens = NeuralReliabilityEstimator(
        ALL_SIGNAL_COLUMNS, hidden_dim=32, dropout=0.2, lr=0.005, epochs=120, ensemble_size=5, seed=42
    ).fit(df_val_lora, val_y)

    coverages = np.linspace(0.05, 1.0, 20)
    panels = [
        (
            "FUNSD Test (In-Domain OCR, N=898)",
            sig_dir / "funsd_test_ocr_pipe.csv",
            sig_dir / "funsd_test_ocr_lora.csv",
            _load_targets(
                Path("artifacts/experiments/FUNSD-FINAL-TEST-001/funsd_test_qa_examples.json"),
                Path("artifacts/experiments/FUNSD-FINAL-TEST-001/qa_test_predictions.json"),
                "layoutlm_docqa__rapidocr__full_page_rapidocr",
            ),
        ),
        (
            "CORD Test (Zero-Shot OOD Receipts, N=520)",
            sig_dir / "cord_ood_rapidocr_pipe.csv",
            sig_dir / "cord_ood_rapidocr_lora.csv",
            _load_targets(
                Path("data/processed/cord_ood/qa_examples.json"),
                EXP_DIR / "cord_ood_rapidocr_qa_preds.json",
            ),
        ),
        (
            "DocVQA (Zero-Shot OOD Industry Docs, N=308)",
            sig_dir / "docvqa_ood_rapidocr_pipe.csv",
            sig_dir / "docvqa_ood_rapidocr_lora.csv",
            _load_targets(
                Path("data/processed/docvqa_ood/qa_examples.json"),
                EXP_DIR / "docvqa_ood_rapidocr_qa_preds.json",
            ),
        ),
    ]

    # Figure 1: Risk-Coverage across in-domain FUNSD & OOD benchmarks
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), sharey=True)
    for ax, (title, p_pipe, p_lora, y_arr) in zip(axes, panels, strict=True):
        df_p = pd.read_csv(p_pipe)
        df_l = pd.read_csv(p_lora)
        s_base = df_l["raw_confidence"].to_numpy(dtype=np.float64)
        s_pipe = est_pipe.predict_proba(df_p)
        s_lora = est_lora.predict_proba(df_l)
        s_ens = est_ens.predict_proba(df_l)

        ax.plot(coverages * 100, _compute_rc_curve(s_base, y_arr, coverages), "--", color="#6b7280", lw=1.8, label="Base Confidence")
        ax.plot(coverages * 100, _compute_rc_curve(s_pipe, y_arr, coverages), "-.", color="#2563eb", lw=1.8, label="Pipe Unfinetuned NLI")
        ax.plot(coverages * 100, _compute_rc_curve(s_lora, y_arr, coverages), "-", color="#059669", lw=2.2, label="Struct. LoRA-NLI (Linear)")
        ax.plot(coverages * 100, _compute_rc_curve(s_ens, y_arr, coverages), ":", color="#111827", lw=2.0, label="Struct. LoRA-NLI (Ensemble)")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Coverage (%)")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Selective Risk (1 - Precision)")
    axes[0].legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_risk_coverage_in_domain_and_ood.pdf")
    fig.savefig(FIG_DIR / "fig1_risk_coverage_in_domain_and_ood.png", dpi=220)
    plt.close(fig)

    # Figure 2: Split Conformal Risk Control audit (Empirical vs Target alpha)
    cdf = pd.read_csv(EXP_DIR / "conformal_risk_audit.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    alphas = np.array([0.01, 0.03, 0.05, 0.10])
    for ax, (model_key, subtitle) in zip(
        axes,
        [("lora_linear", "Structured LoRA-NLI + Linear"), ("lora_ensemble", "Structured LoRA-NLI + Deep Ensemble")],
        strict=True,
    ):
        ax.plot(alphas, alphas, "--", color="#dc2626", lw=1.5, label="Target Risk Bound (y = alpha)")
        for ds, label, col, marker in [
            ("funsd_test_rapidocr", "FUNSD Test (In-Domain)", "#059669", "o"),
            ("cord_ood_rapidocr", "CORD (Zero-Shot OOD)", "#2563eb", "s"),
            ("docvqa_ood_rapidocr", "DocVQA (Zero-Shot OOD)", "#7c3aed", "^"),
        ]:
            sub = cdf[(cdf["dataset"] == ds) & (cdf["model"] == model_key)].sort_values("alpha")
            ax.plot(sub["alpha"], sub["uncond_hallucination_rate"], f"-{marker}", color=col, lw=1.8, label=label)
        ax.set_title(subtitle, fontsize=10)
        ax.set_xlabel("Target Conformal Risk Tolerance (alpha)")
        ax.set_ylabel("Empirical Hallucination Rate")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_conformal_risk_guarantee.pdf")
    fig.savefig(FIG_DIR / "fig2_conformal_risk_guarantee.png", dpi=220)
    plt.close(fig)

    # Figure 3: Calibration ECE & Valid NLI False-Rejection Reduction
    test_ocr_df = pd.read_csv(EXP_DIR / "funsd_test_rapidocr_metrics.csv")
    rep = json.loads((EXP_DIR / "summary_report.json").read_text(encoding="utf-8"))
    flags = rep["significance_tests_funsd_test_rapidocr"]["nli_negative_flags"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    methods_short = ["Base\nConf", "Temp\nScale", "Pipe\nNLI", "Struct.\nLoRA-NLI", "LoRA\nEnsemble"]
    eces = test_ocr_df["reliability_ece"].to_numpy()
    briers = test_ocr_df["reliability_brier"].to_numpy()
    x = np.arange(len(methods_short))
    ax1.bar(x - 0.18, eces, 0.35, color="#94a3b8", label="ECE (lower better)")
    ax1.bar(x + 0.18, briers, 0.35, color="#059669", label="Brier Score (lower better)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(methods_short, fontsize=8.5)
    ax1.set_ylabel("Calibration Error / Brier")
    ax1.set_title("FUNSD Test Calibration (RapidOCR, N=898)", fontsize=10)
    ax1.legend(fontsize=8)
    ax1.grid(axis="y", alpha=0.25)

    cats = ["Pipe + Unfinetuned\nNLI Verifier", "Structured Spatial +\nLoRA-NLI Verifier"]
    vals = [flags["pipe_on_valid_answers"], flags["lora_on_valid_answers"]]
    bars = ax2.bar(cats, vals, width=0.45, color=["#64748b", "#059669"])
    for bar, v in zip(bars, vals, strict=True):
        ax2.text(bar.get_x() + bar.get_width() / 2.0, v + 2, f"{v}", ha="center", fontweight="bold")
    ax2.set_ylim(0, max(vals) + 20)
    ax2.set_ylabel("False NLI Negative Flags on Valid Answers")
    ax2.set_title("44% Reduction in False NLI Rejections", fontsize=10)
    ax2.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_calibration_and_false_rejection.pdf")
    fig.savefig(FIG_DIR / "fig3_calibration_and_false_rejection.png", dpi=220)
    plt.close(fig)

    # Figure 4: Multi-Genre LoRA-NLI Generalization & Shift-Weighted Conformal Risk Control
    mg_dir = Path("artifacts/experiments/TRUSTDOC-MULTIGENRE-OOD-001")
    if (mg_dir / "conformal_standard_vs_weighted.csv").is_file():
        b_names = [
            ("funsd_test_rapidocr_metrics.csv", "FUNSD Test\n(N=898)"),
            ("cord_ood_rapidocr_metrics.csv", "CORD OOD\n(N=520)"),
            ("docvqa_ood_rapidocr_metrics.csv", "DocVQA OOD\n(N=308)"),
        ]
        m_keys = [
            ("4_pipe_unfinetuned_nli", "Pipe Unfinetuned NLI", "#64748b"),
            ("6_funsd_lora_nli_linear", "FUNSD-Only LoRA-NLI", "#f59e0b"),
            ("9_multigenre_lora_nli_linear", "Multi-Genre LoRA-NLI", "#059669"),
            ("10_multigenre_lora_nli_res_ens", "Multi-Genre Res. Ens.", "#111827"),
        ]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.1))
        x_idx = np.arange(len(b_names))
        width = 0.19
        for offset_i, (mkey, mlabel, mcol) in enumerate(m_keys):
            eces_mg = []
            for fname, _ in b_names:
                mdf = pd.read_csv(mg_dir / fname)
                val = float(mdf.loc[mdf["method"] == mkey, "reliability_ece"].iloc[0])
                eces_mg.append(val)
            ax1.bar(x_idx + (offset_i - 1.5) * width, eces_mg, width, color=mcol, label=mlabel)
        ax1.set_xticks(x_idx)
        ax1.set_xticklabels([lbl for _, lbl in b_names], fontsize=9)
        ax1.set_ylabel("Reliability ECE (lower better)")
        ax1.set_title("Cross-Genre Calibration: Single vs. Multi-Genre LoRA", fontsize=10)
        ax1.legend(fontsize=7.8, loc="upper left")
        ax1.grid(axis="y", alpha=0.25)

        scdf = pd.read_csv(mg_dir / "conformal_standard_vs_weighted.csv")
        doc_crc = scdf[scdf["dataset"] == "docvqa_ood_rapidocr"]
        alphas_mg = np.array([0.01, 0.03, 0.05, 0.10])
        ax2.plot(alphas_mg, alphas_mg, "--", color="#dc2626", lw=1.5, label="Target Risk Bound (y = alpha)")
        for model_key, cmode, lbl, col, mk in [
            ("mg_linear", "standard_split_crc", "Standard Split CRC (Linear)", "#64748b", "o"),
            ("mg_linear", "weighted_shift_crc", "Shift-Weighted CRC (Linear)", "#059669", "s"),
            ("mg_res_ensemble", "weighted_shift_crc", "Shift-Weighted CRC (Res. Ens.)", "#111827", "^"),
        ]:
            sub = doc_crc[
                (doc_crc["model"] == model_key) & (doc_crc["conformal_mode"] == cmode)
            ].sort_values("alpha")
            ax2.plot(
                sub["alpha"],
                sub["uncond_hallucination_rate"],
                f"-{mk}",
                color=col,
                lw=1.8,
                label=lbl,
            )
        ax2.set_title("DocVQA Shift: Standard vs. Weighted Conformal Risk", fontsize=10)
        ax2.set_xlabel("Target Conformal Risk Tolerance (alpha)")
        ax2.set_ylabel("Empirical Hallucination Rate")
        ax2.legend(fontsize=7.8, loc="upper left")
        ax2.grid(alpha=0.25)

        fig.tight_layout()
        fig.savefig(FIG_DIR / "fig4_multigenre_and_shift_conformal.pdf")
        fig.savefig(FIG_DIR / "fig4_multigenre_and_shift_conformal.png", dpi=220)
        plt.close(fig)

    print("Generated publication figures in", FIG_DIR)


if __name__ == "__main__":
    main()
