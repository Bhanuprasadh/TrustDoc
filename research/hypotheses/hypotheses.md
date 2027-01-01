# Research Hypotheses

All hypotheses below are grounded in our literature review (`P001`–`P014`) and remain **unverified** until tested by controlled experiments.

## H1 — Multimodal & Layout Representation
Integrating textual semantics and 2D spatial layout features significantly improves document entity classification and key-value/QA performance over handcrafted scalar features and text-only models on FUNSD, while introducing measurable sensitivity to OCR degradation compared with oracle annotations.

## H2 — Evidence Verification Reduces Unsupported Answers
Adding retrieval-grounded evidence alignment and claim-evidence verification significantly reduces the unsupported answer rate and detects unanswerable/layout-perturbed document queries (following `DocScope` / `VRD-UQA` failure modes) compared with unverified extractive/generative QA baselines.

## H3 — Multi-Signal Calibrated Selective Answering Improves Risk-Coverage
A calibrated reliability estimator combining base predictive uncertainty, evidence sufficiency/consistency, and document/OCR quality signals achieves lower **AURC** and lower **selective risk at matched coverage** (e.g., 50%, 70%, 80%, 90%) than raw softmax confidence, Temperature Scaling alone, or single-signal abstention baselines.

## H4 — Resource-Efficient Trade-Offs on Apple Silicon
Parameter-efficient (`LoRA`) and compact encoder/verifier configurations maintain competitive selective risk and calibration while substantially reducing peak memory, model footprint, and inference latency compared with larger unadapted multimodal backbones.

## Validation Requirements

- Document-level disjoint splits with dedicated calibration folds (zero leakage from early-stopping validation or held-out test splits).
- Multi-seed evaluation (mean ± std across >= 5 seeds where stochastic training applies).
- Matched-coverage risk-coverage comparisons (`AURC`, `Risk@Cov`), `ECE`, `Brier`, `NLL`, `ANLS`/`EM`, and Apple Silicon latency/memory profiling.
- Controlled ablation studies removing visual, spatial, evidence-verification, document-quality, and calibration components.
