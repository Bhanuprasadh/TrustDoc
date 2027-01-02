# Systematic Literature Review — Synthesis Notes

**Status:** Expanded systematic review of 23 core verified papers (`P001`–`P023`) completed (`2027-01-02`), directly aligned with our central research question: *How can deep learning systems understand documents while providing reliable, calibrated and evidence-supported predictions?* All metadata, venues, methods, and findings are verified against published/preprint sources in [papers.csv](papers.csv).

---

## Thematic Synthesis

### Theme 1 — Document Understanding Paradigms & Bottlenecks (`P001`–`P005`, `P021`–`P023`)
- **OCR + Multimodal Layout Encoders (`LayoutLM`, `LayoutLMv3`, `LiLT`)**: Incorporating 2D bounding-box positional embeddings and visual/layout attention substantially outperforms text-only encoders on forms (`FUNSD`) and receipts (`CORD`), while `LiLT` shows layout-text interaction can be modularly decoupled across backbones. Yet 512-token context limits and **strict sensitivity to upstream OCR errors and scan noise** cause silent cascading failures.
- **OCR-Free & Multi-Page Benchmarks (`Donut`, `DUDE`)**: Removing OCR avoids text-detection cascades, yet introduces autoregressive hallucinations and weakens box-level spatial grounding. `DUDE` (`ICCV 2023`) explicitly highlights that multi-industry multi-page DocVQA systems fail badly on natively unanswerable queries and exhibit poor `ECE`/`AURC`.

### Theme 2 — Predictive Uncertainty, Calibration & Selective Risk (`P006`, `P007`, `P015`–`P020`)
- **Uncertainty Approximation vs Post-Hoc Calibration (`Gal & Ghahramani`, `Lakshminarayanan et al.`, `Sensoy et al.`, `Guo et al.`)**: MC Dropout (`P015`), Deep Ensembles (`P016`), and Evidential Dirichlet heads (`P018`) capture epistemic uncertainty, whereas single-scalar Temperature Scaling (`P006`) improves `ECE`/`NLL` **without altering selective ranking (`AURC`)**.
- **Failure Under Distribution Shift (`Ovadia et al., 2019`; `Kamath et al., 2020`)**: Post-hoc calibration fitted in-domain degrades sharply under covariate corruption and domain shift (`P019`). Selective QA under shift (`P007`) requires an external error-prediction calibrator trained on informative uncertainty and input cues.
- **Finite-Sample Selective Guarantees (`Geifman & El-Yaniv, 2017`; `Conformal Risk Control, ICLR 2024`)**: Split Conformal Risk Control (`P020`) calibrates monotonic decision thresholds $\hat{\lambda}(\alpha)$ on held-out calibration folds to provide distribution-free finite-sample bounds ($\mathbb{E}[L(T_\lambda(X), Y)] \le \alpha$) over any bounded risk (e.g., unsupported hallucination rate).

### Theme 3 — Abstention & Unanswerability in Modern VLMs (`P010`, `P013`)
- **Scaling & Reasoning Do Not Solve Abstention (`AbstentionBench`, NeurIPS 2025)**: Across 20 datasets (`>35,000` questions), increasing LLM scale yields minimal abstention gains, and reasoning fine-tuning degrades abstention by **24% on average**.
- **Visual LLM Failure on Unanswerable Documents (`VRD-UQA`, AAAI 2026)**: When valid document queries are perturbed across entities, layouts, or pages, 12 state-of-the-art Visual LLMs routinely hallucinate plausible answers instead of abstaining—even under explicit abstention prompts.

### Theme 4 — Evidence Retrieval, Grounding & Verifiable Attribution (`P009`, `P011`, `P012`, `P014`)
- **Retrieval Cascade (`MMDocRAG`, NeurIPS 2025)**: Layout-aware quote retrieval outperforms text-only RAG, yet retrieval and parsing errors cascade.
- **Right Answer, Wrong Reason (`DocScope`, NeurIPS 2026; `DocAttriBench`, BMVC 2026; `M3Grounder`, CVPR 2026)**: Even strong MLLMs ground answers in wrong layout blocks (`Complete@Correct <= 29–38.3%`), and fine-grained mask grounders omit uncertainty calibration and abstention under computational constraints.

---

## Consolidated Research Gap for TrustDoc

1. **Disjoint Evidence Verification & Uncertainty Literature**: Grounding/attribution papers (`P009`, `P011`, `P012`, `P014`) rely on heavy VLM judges without calibrated uncertainty or conformal risk guarantees, while uncertainty/calibration/conformal methods (`P006`, `P015`–`P020`) ignore 2D spatial layout relations, OCR degradation, and claim-evidence entailment.
2. **Pipe-Linearization Failure on Structured NLI Verification**: Off-the-shelf NLI verifiers fail on flat text concatenations of codes/dates/tables (causing high false-abstention rates), motivating **structure-aware spatial linearization paired with parameter-efficient LoRA verifier adaptation**.
3. **Lack of Cross-Domain OOD & Conformal Risk Evaluation on Resource-Constrained Hardware**: Few CPU/edge-capable document architectures test zero-shot transfer across diverse document distributions (`FUNSD` forms → `CORD` receipts → `DUDE`/`DocVQA` unanswerable pages) with finite-sample conformal error bounds and matched-coverage evaluation.
