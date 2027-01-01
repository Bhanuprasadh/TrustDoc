# TrustDoc Ablation Study: Multi-Signal Reliability Estimation

Source experiment: `TRUSTDOC-VERIFICATION-SELECTIVE-001` (`artifacts/experiments/TRUSTDOC-VERIFICATION-SELECTIVE-001/`).
Evaluation protocol: 5-fold document-level `GroupKFold` (`N = 651` queries across `30` FUNSD validation documents; `423` answerable, `228` unanswerable).

## Leave-One-Group-Out Ablations (`layoutlm_full_page_rapidocr`)

| Configuration | Rel. ECE | Brier | NLL | AURC | Answerable AUROC | Risk @ 50% | Unsupp @ 50% |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`5_trustdoc_multi_signal` (Full)** | 0.0281 | **0.1521** | **0.4498** | **0.4064** | 0.9517 | 0.3879 | 0.0351 |
| `ablation_no_base_uncertainty` | 0.0271 | 0.1600 | 0.4672 | 0.4245 | 0.9541 | 0.4067 | 0.0307 |
| `ablation_no_evidence_relevance` | **0.0105** | 0.1582 | 0.4685 | 0.4094 | 0.8950 | 0.4036 | 0.1272 |
| `ablation_no_spatial_grounding` | 0.0402 | 0.1567 | 0.4637 | 0.4214 | **0.9568** | 0.3939 | 0.0263 |
| `ablation_no_nli_consistency` | 0.0342 | 0.1550 | 0.4564 | 0.4156 | 0.9479 | 0.3891 | 0.0439 |
| `ablation_no_document_quality` | 0.0191 | 0.1529 | 0.4502 | 0.4135 | 0.9550 | **0.3853** | **0.0219** |

## Key Ablation Findings

1. **Every Signal Group Contributes on RapidOCR**: Removing any of the 5 signal groups degrades `Brier`, `NLL`, and `AURC` relative to the full `TrustDoc` multi-signal estimator (`0.4064` AURC, `0.1521` Brier, `0.4498` NLL).
2. **Evidence Relevance Drives Unanswerable Rejection**: Dropping `evidence_relevance` slashes `Answerable Detection AUROC` (`0.9517` → `0.8950`) and increases `Unsupported Answer Rate @ 50%` by **3.6x** (`3.51%` → `12.72%`).
3. **Base Uncertainty + Spatial Grounding Drive Selective Ranking**: Dropping `base_uncertainty` or `spatial_grounding` causes the largest AURC degradations (`0.4064` → `0.4245` and `0.4214`), confirming that model confidence and form spatial proximity are complementary.
4. **NLI Consistency Improves Calibration & Ranking**: Dropping `nli_consistency` worsens `ECE` (`0.0281` → `0.0342`), `AURC` (`0.4064` → `0.4156`), and `Unsupported @ 50%` (`3.51%` → `4.39%`).
