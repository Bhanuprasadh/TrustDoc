# TrustDoc — Next Steps

Ordered queue of next actionable tasks. Work on one logically complete unit at a time.

## 1. Refactor Shared Evaluation & Reliability Logic into `src/trustdoc/` (Priority: High)
- Extract duplicated confusion matrix, classification report, ECE, Brier, NLL, and risk-coverage/AURC logic out of `scripts/15_evaluate_numpy_mlp.py`, `scripts/16_analyze_reliability.py`, and `scripts/21_train_classical_baselines.py` into a tested `src/trustdoc/evaluation/` module.
- Define Pydantic output/prediction schemas in `src/trustdoc/schemas/`.
- Add multi-seed experiment runner support (`[42, 123, 456]` or 5 seeds) so baselines report mean ± std rather than single-seed point estimates.

## 2. Systematic Literature Review & Research Gap Locking (Priority: High)
- Review and populate all 14 candidate papers (`P001`–`P014`) in `research/literature_review/papers.csv` and synthesize findings in `research/literature_review/notes.md`.
- Finalize the exact novelty claim in `research/research_gap/gap_analysis.md` and lock down target QA + unanswerable benchmarks (e.g., FUNSD key-value/QA + DocVQA / unanswerable subsets).

## 3. NLP & Layout-Aware Baselines + OCR Pipeline (Priority: Medium-High)
- Evaluate adding `transformers`, `datasets`, and lightweight OCR tooling compatible with Apple Silicon.
- Build text-only (BERT/MiniLM), spatial-only, and layout-aware multimodal baselines (e.g., LayoutLMv3) on FUNSD with controlled ablations.
- Integrate OCR preprocessing to measure the real-world gap between oracle inputs and OCR outputs.
