# TrustDoc — Next Steps

Ordered queue of next actionable tasks. Work on one logically complete unit at a time.

## 1. Evidence Retrieval & Document QA Pipeline (Phase 6–7 / M6–M7 — Priority: High)
- Build region-level evidence retrieval (`src/trustdoc/retrieval/`): BM25/TF-IDF and lightweight dense sentence-embedding retrieval over document lines/entities (`Recall@K`, `Precision@K`, `MRR`).
- Establish Document QA baselines (`src/trustdoc/qa/`):
  - Track A: FUNSD key-value / question-answer linking & extractive QA (`EM`, `ANLS`, `F1`).
  - Track B: DocVQA validation subset + synthetic entity/layout-perturbed **unanswerable queries** (inspired by `VRD-UQA` / `AbstentionBench`) to test unsupported answer rates.

## 2. Evidence Alignment, Verification & Trustworthy Decision Core (Phase 8–9 / M8–M10 — Priority: High)
- Implement dedicated calibration folding (preventing validation/early-stopping leakage).
- Implement Temperature Scaling, predictive uncertainty estimation (entropy, margin, MC Dropout / ensemble disagreement), and NLI/consistency evidence verification.
- Implement the **TrustDoc Multi-Signal Reliability Estimator** and 3-way `ANSWER / REVIEW / ABSTAIN` policy under `src/trustdoc/core/`, comparing matched-coverage `AURC`, `ECE`, `Brier`, and unsupported answer rates against baselines (`H2`, `H3`).

## 3. Robustness, Apple Silicon Efficiency (`LoRA`) & End-to-End Demo (Phase 10–14 / M11–M13 — Priority: Medium)
- Evaluate synthetic scan degradation (`blur`, `gaussian_noise`, `downscale`) and OCR noise robustness (`H3`).
- Benchmark `LoRA` / lightweight encoders (`MiniLM` / `DistilBERT` / `LayoutLM`) against `LayoutLMv3` on Apple M1 memory & latency (`H4`).
- Build integration tests, FastAPI/CLI demo, and complete `research/paper/manuscript.md` & `research/thesis/thesis.md`.
