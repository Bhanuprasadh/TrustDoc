# TrustDoc — Next Steps

Ordered queue of next actionable tasks. Work on one logically complete unit at a time.

## 1. Evidence Alignment & Verification (`Phase 8 / M8` — Priority: High)
- Implement `src/trustdoc/verification/`:
  - Claim-evidence relevance & spatial-lexical alignment scoring (checking whether the extracted answer span actually grounds to retrieved/nearby regions with consistent question-answer adjacency).
  - Lightweight NLI / cross-encoder entailment & sufficiency scoring (using open-source compact verifier models such as `cross-encoder/nli-deberta-v3-small` or `roberta` verifier) to detect unsupported/hallucinated QA answers (`H2`).
  - Evaluate Unsupported Answer Rate reduction on `FUNSD-RETRIEVAL-QA-001` (`651` queries) across raw vs verified `LayoutLM-DocQA`.

## 2. Uncertainty, Calibration & Selective Answering Core (`Phase 9 / M9–M10` — Priority: High)
- Implement dedicated out-of-fold / document-level calibration splitting (zero leakage).
- Implement `src/trustdoc/core/`:
  - Temperature Scaling (`Guo et al.`) + predictive uncertainty (entropy, margin, MC Dropout / ensemble disagreement).
  - **TrustDoc Multi-Signal Calibrated Reliability Estimator** fusing predictive uncertainty + evidence relevance/sufficiency + consistency + document/OCR quality into a calibrated risk score and 3-way `ANSWER / REVIEW / ABSTAIN` policy.
  - Benchmark matched-coverage `Risk@Coverage`, `AURC`, `ECE`, `Brier`, and robustness under synthetic scan degradations (`blur`, `gaussian_noise`, `downscale`) (`H3`).

## 3. Resource-Efficient Optimization, Ablations, Demo & Manuscript (`Phase 10–14 / M11–M13` — Priority: Medium)
- Benchmark `LoRA` / lightweight encoders and Apple Silicon latency/memory trade-offs (`H4`).
- Run final held-out FUNSD test evaluation (`50` docs) ONCE after locking all hyperparameters, build FastAPI/CLI demo + integration tests, and complete `research/paper/manuscript.md` & `research/thesis/thesis.md`.
