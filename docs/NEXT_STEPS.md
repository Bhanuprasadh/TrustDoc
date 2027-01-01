# TrustDoc — Next Steps

Ordered queue of next actionable tasks. Work on one logically complete unit at a time.

## 1. NLP & Layout-Aware Document Understanding (Phase 5 / M5 — Priority: High)
- Add `transformers`, `datasets`, and `accelerate` compatible with Apple Silicon CPU/MPS.
- Implement text-only (`bert-base-uncased` / `distilbert`), spatial-only, and layout-aware multimodal (`microsoft/layoutlmv3-base`) entity classification & key-value linking on FUNSD with multi-seed evaluation, `AURC`, `ECE`, and Apple Silicon latency/memory profiling.
- Quantify **oracle-input vs cached RapidOCR-input** degradation (`H1`).

## 2. Evidence Retrieval & Document QA Baseline (Phase 6–7 / M6–M7 — Priority: High)
- Implement region-level evidence retrieval (`src/trustdoc/retrieval/`) over FUNSD & DocVQA document regions (`Recall@K`, `MRR`).
- Build lightweight extractive/DocQA baseline evaluated with `ANLS` / `Exact Match` and create entity/layout-perturbed unanswerable queries (inspired by `VRD-UQA`).

## 3. Core Trustworthy AI Pipeline: Calibration, Verification & Selective Policy (Phase 8–9 / M8–M10 — Priority: High)
- Partition a dedicated calibration fold (zero leakage from early-stopping validation or held-out test splits).
- Implement Temperature Scaling, predictive uncertainty estimation, claim-evidence verification, and the 3-way `ANSWER / REVIEW / ABSTAIN` reliability estimator fusing uncertainty + evidence + document/OCR quality under `src/trustdoc/core/`.
