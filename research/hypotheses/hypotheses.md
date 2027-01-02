# Research Hypotheses

**Central Research Question:** *How can deep learning systems understand documents while providing reliable, calibrated and evidence-supported predictions?*

All hypotheses below are grounded in our systematic literature review (`P001`–`P023`). Hypotheses `H1`–`H4` have initial FUNSD validation/test evidence; `H5`–`H6` extend the framework to structure-aware LoRA verification, Conformal Risk Control, and cross-domain OOD generalization.

## H1 — Multimodal & Layout Representation
Integrating textual semantics and 2D spatial layout features significantly improves document entity classification and key-value/QA performance over handcrafted scalar features and text-only models on FUNSD, while introducing measurable sensitivity to OCR degradation compared with oracle annotations.

## H2 — Evidence Verification Reduces Unsupported Answers
Adding retrieval-grounded evidence alignment and claim-evidence verification significantly reduces the unsupported answer rate and detects unanswerable/layout-perturbed document queries (following `DocScope` / `VRD-UQA` / `DUDE` failure modes) compared with unverified extractive/generative QA baselines.

## H3 — Multi-Signal Calibrated Selective Answering Improves Risk-Coverage
A calibrated reliability estimator combining base predictive uncertainty, evidence sufficiency/consistency, and document/OCR quality signals achieves lower **AURC** and lower **selective risk at matched coverage** than raw softmax confidence, Temperature Scaling alone, MC Dropout alone, or single-signal abstention baselines.

## H4 — Resource-Efficient Trade-Offs on Limited Compute
Parameter-efficient (`LoRA`) and compact encoder/verifier configurations maintain competitive selective risk and calibration while substantially reducing trainable parameters, peak memory, and inference latency compared with larger unadapted multimodal backbones.

## H5 — Structure-Aware Spatial Linearization & LoRA Verifier Adaptation
Replacing flat text-concatenated NLI premises with structured 2D layout-relational linearization paired with parameter-efficient rank-8 LoRA verifier adaptation significantly reduces false abstentions on valid numeric/code form fields while preserving low unanswerable hallucination leakage.

## H6 — Conformal Risk Control & Zero-Shot Out-of-Distribution Transfer
Calibrating selective thresholds via Split Conformal Risk Control (`P020`) controls expected unsupported answer risk near target $\alpha$, and combining spatial grounding + adapted NLI verification improves calibration (`ECE`/`AURC`) under zero-shot cross-domain OOD transfer (`FUNSD` → `CORD` / `DUDE`).

## Validation Requirements

- Zero personal or private documents in datasets, code, or artifacts; strictly public benchmarks only.
- Document-level disjoint splits with dedicated calibration folds (`GroupKFold` / split CRC calibration; zero held-out test leakage).
- Multi-seed evaluation and paired bootstrap 95% confidence intervals + statistical significance tests.
- Multi-dataset evaluation (`FUNSD`, `CORD`, and `DUDE` / unanswerable DocVQA) with matched-coverage Risk-Coverage, `ECE`, `Brier`, `NLL`, `ANLS`/`EM`, and CPU latency profiling.
