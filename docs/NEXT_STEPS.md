# TrustDoc — Next Steps

Ordered queue of next actionable tasks. Work on one logically complete unit at a time.

## 1. Final Held-Out FUNSD Test Evaluation & Error Analysis (`Phase 12 / M13` — Priority: High)
- Run the **one-time final locked benchmark evaluation** on the **50 official FUNSD held-out test documents**:
  - Entity classification (`RandomForest`, `TorchMLP`, `DistilBERT`, `LayoutLMv3` + OOF Temperature Scaling).
  - RapidOCR extraction & end-to-end Document QA + TrustDoc Multi-Signal Selective Answering (`EM`, `ANLS`, `AURC`, `ECE`, `Brier`, `Unsupported Answer Rate`, 3-way `ANSWER / REVIEW / ABSTAIN`).
- Perform qualitative failure & error analysis in `research/error_analysis/funsd_test_error_analysis.md`.

## 2. Research Publication Manuscript & M.Tech Thesis (`Phase 13–14 / M13` — Priority: High)
- Author the complete peer-reviewed-style research paper in `research/paper/manuscript.md` (Abstract, Introduction, Related Work citing `P001`–`P014`, Research Gap, Methodology, Mathematical Formulation, Experimental Setup, Results, Ablations, Limitations, Conclusion, References).
- Author the comprehensive M.Tech thesis document in `research/thesis/thesis.md`.
