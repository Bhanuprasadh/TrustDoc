# TrustDoc — Next Steps

Ordered queue of next actionable tasks. Work on one logically complete unit at a time.

## 1. Systematic Literature Review & Research Gap Locking (Priority: High)
- Review and populate all 14 candidate papers (`P001`–`P014`) in `research/literature_review/papers.csv` and synthesize findings in `research/literature_review/notes.md`.
- Finalize the exact novelty claim in `research/research_gap/gap_analysis.md` and lock down target QA + unanswerable benchmarks (e.g., FUNSD key-value/QA + DocVQA / unanswerable subsets).

## 2. NLP & Layout-Aware Baselines + OCR Pipeline (Priority: High)
- Evaluate adding `transformers`, `datasets`, and lightweight OCR tooling compatible with Apple Silicon.
- Build text-only (BERT/MiniLM), spatial-only, and layout-aware multimodal baselines (e.g., LayoutLMv3) on FUNSD with controlled multi-seed ablations.
- Integrate OCR preprocessing to measure the real-world gap between oracle inputs and OCR outputs.

## 3. Evidence Retrieval, QA & Core Trustworthy Decision Pipeline (Priority: Medium-High)
- Implement region-level evidence retrieval, document QA baseline, and claim/evidence alignment.
- Implement learned calibration (Temperature Scaling on dedicated calibration folds), uncertainty estimation, and the 3-way `ANSWER / REVIEW / ABSTAIN` policy under `src/trustdoc/core/`.
