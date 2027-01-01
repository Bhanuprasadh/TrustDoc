# Systematic Literature Review — Synthesis Notes

**Status:** Initial review of all 14 core candidate papers (`P001`–`P014`) completed (`2027-01-01`). All metadata, venues, methods, and findings are verified against published/preprint sources recorded in [papers.csv](papers.csv).

---

## Thematic Synthesis

### Theme 1 — Document Understanding Paradigms & Bottlenecks (`P001`–`P005`)
- **OCR + Multimodal Layout Encoders (`LayoutLM`, `LayoutLMv3`)**: Incorporating 2D bounding-box positional embeddings and visual patch features substantially improves form entity classification and DocVQA over text-only Transformers (`BERT` F1 ~70.72 → `LayoutLM-Large` F1 79.27 on `FUNSD`). However, both architectures are constrained by `512`-token windows, extractive span limits, and **strict sensitivity to upstream OCR errors and scan noise**.
- **OCR-Free Generative VLMs (`Donut`)**: Removing OCR avoids pipeline error propagation and handles JSON/free-form generation on `DocVQA`, yet introduces **autoregressive hallucination**, lacks native bounding-box spatial anchoring, and suffers from input image downscaling on dense text.
- **Implication for TrustDoc**: Neither OCR+layout nor OCR-free architectures alone guarantee trustworthy outputs. TrustDoc must benchmark **text-only vs layout-aware vs OCR-degraded** settings explicitly (H1) and propagate document/OCR quality signals into downstream reliability decisions.

### Theme 2 — Calibration & Selective Prediction (`P006`, `P007`)
- **Post-Hoc Calibration vs Ranking (`Guo et al., 2017`)**: Modern neural networks are systematically overconfident. Single-parameter **Temperature Scaling** reduces Expected Calibration Error (`ECE`) and `NLL` without altering accuracy—meaning it **cannot change confidence ordering (`AURC`)** when a model is wrong with high relative confidence.
- **Domain-Shift Selective QA (`Kamath et al., 2020`)**: Under domain shift, raw softmax probabilities fail badly. Training a separate **error-prediction calibrator** over model/input features improved coverage at `80%` accuracy from `48%` to `56%`.
- **Implication for TrustDoc**: Our own 5-seed baseline results confirm this distinction—`torch_mlp` had lower `NLL` than `Random Forest` (`0.7503` vs `0.8543`), yet `Random Forest` achieved substantially better selective ranking (`AURC 0.1310` vs `0.1703`). TrustDoc therefore separates **post-hoc calibration (`ECE`/`Brier`)** from **multi-signal selective risk scoring (`AURC`, matched-coverage risk)**, fitted strictly on an independent calibration fold.

### Theme 3 — Abstention & Unanswerability in Modern VLMs (`P010`, `P013`)
- **Scaling & Reasoning Do Not Solve Abstention (`AbstentionBench`, NeurIPS 2025)**: Across 20 datasets (`>35,000` questions), increasing LLM scale yields minimal abstention gains, and reasoning fine-tuning actually *degrades* abstention by **24% on average** due to overconfident fabrication.
- **Visual LLM Failure on Unanswerable Documents (`VRD-UQA`, AAAI 2026)**: When valid document queries are perturbed across entities, layout regions, or pages, 12 state-of-the-art Visual LLMs routinely hallucinate plausible answers instead of abstaining—even under explicit abstention prompting.
- **Implication for TrustDoc**: TrustDoc cannot rely on prompting or model scale for trustworthiness; it requires explicit **evidence verification + calibrated abstention** tested on perturbed/unanswerable document queries.

### Theme 4 — Evidence Retrieval, Grounding & Verifiable Attribution (`P009`, `P011`, `P012`, `P014`)
- **Retrieval Cascade (`MMDocRAG`, NeurIPS 2025)**: Layout-aware visual/quote retrieval outperforms text-only RAG, but layout/retrieval errors cascade severely and open-source VLMs struggle with long multimodal evidence.
- **Right Answer, Wrong Reason (`DocScope`, NeurIPS 2026; `DocAttriBench`, BMVC 2026)**: Across both long-PDF trajectories (`Complete@Correct <= 29–38.3%`) and element-level attribution (`295,554` QA pairs), strong MLLMs frequently output the right text answer while grounding it in wrong pages or irrelevant layout blocks.
- **Fine-Grained Grounding Without Calibration (`M3Grounder`, CVPR 2026)**: Pixel-level multi-granular masks (`GroundingDocQA`) fix coarse box bleed, yet focus purely on localization accuracy without uncertainty calibration, OOD/degradation awareness, or lightweight deployment.

---

## Consolidated Research Gap for TrustDoc

1. **Fragmented Literature**: Recent 2025–2026 benchmarks isolate either **evidence grounding/attribution** (`MMDocRAG`, `DocScope`, `DocAttriBench`, `M3Grounder`) or **unanswerability detection** (`AbstentionBench`, `VRD-UQA`), almost exclusively using heavy cloud-scale MLLMs/VLMs.
2. **Missing Multi-Signal Reliability Fusion**: Classical calibration (`Guo et al.`) and selective QA (`Kamath et al.`) do not incorporate **document-level visual/OCR quality**, **retrieved evidence sufficiency**, or **answer-evidence consistency** into the abstention decision.
3. **Resource-Constrained Gap**: No lightweight, Apple-Silicon-compatible framework jointly evaluates **evidence-aware verification + calibrated 3-way selective answering (`ANSWER / REVIEW / ABSTAIN`)** under OCR/scan degradation and unanswerable queries with matched-coverage risk-coverage (`AURC`) benchmarks.
