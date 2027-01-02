# Research Gap Analysis

**Status:** Expanded literature-grounded gap analysis (`2027-01-02`, spanning `P001`–`P023`).
**Central Research Question:** *How can deep learning systems understand documents while providing reliable, calibrated and evidence-supported predictions?*

## 1. Established Findings from Existing Literature

1. **Multimodal Layout Matters, OCR Propagates Errors** (`LayoutLM`, `LayoutLMv3`, `LiLT`, `Donut`, `CORD`): Combining text and 2D spatial structure dramatically improves parsing and DocQA over text-only models, while OCR errors or scan blur degrade accuracy and calibration silently.
2. **Uncertainty & Calibration Under Shift** (`Gal & Ghahramani`, `Lakshminarayanan et al.`, `Sensoy et al.`, `Guo et al.`, `Ovadia et al.`): Temperature scaling reduces in-domain `ECE` without improving selective ordering (`AURC`) and degrades under domain shift, while MC Dropout and Deep Ensembles capture epistemic spread without document-evidence alignment.
3. **Formal Selective Risk Control** (`Geifman & El-Yaniv`, `Kamath et al.`, `Angelopoulos et al.`): Split Conformal Risk Control provides finite-sample guarantees on expected risk ($\mathbb{E}[L(T_\lambda(X), Y)] \le \alpha$) using a held-out calibration score, yet remains unexplored when fused with layout-relational document verification.
4. **Frontier Scale Fails Abstention & Grounding** (`AbstentionBench`, `VRD-UQA`, `DUDE`, `MMDocRAG`, `DocScope`, `DocAttriBench`, `M3Grounder`): Even massive VLMs fabricate answers on unanswerable queries (`VRD-UQA`, `DUDE`) and ground answers inaccurately (`DocScope`), without lightweight edge-executable calibration.

## 2. Locked Research Gap

Existing Document AI and Trustworthy ML research remains split along three disconnects:
- **Linear/Unfinetuned Verification Failure**: Naive pipe-concatenated NLI verification fails on structured form key-value fields (e.g., phone/date/fax tuples in our held-out FUNSD diagnostic: `471` `weak_nli_evidence_support` flags and `42` false abstentions).
- **Heuristic Thresholds Without Risk Guarantees**: Calibrators typically report aggregate `ECE` or fixed heuristic cutoffs instead of coupling neural uncertainty, spatial evidence grounding, and **Conformal Risk Control (CRC)** to bound hallucination leakage at target tolerances $\alpha$.
- **Single-Domain Form Evaluation**: Most lightweight selective DocQA studies evaluate only one dataset without testing **zero-shot cross-domain OOD transfer** (`FUNSD` forms → `CORD` receipts / `DUDE` multi-domain unanswerable documents) under real OCR shifts and modest CPU compute budgets.

## 3. Proposed TrustDoc Deep Learning & NLP Architecture

1. **Structure-Aware Spatial Linearization + LoRA-Adapted NLI Verifier**: Encodes 2D spatial relationships (`[Field -> Candidate Value | Spatial Relation | Distance | OCR Confidence]`) and adapts `nli-deberta-v3-small` using pure-PyTorch rank-8 `LoRA` (`<1%` trainable weights) to verify claim-evidence consistency accurately on noisy structured text.
2. **Deep Uncertainty & Multi-Signal Reliability Fusion**: Benchmarks MC Dropout predictive entropy/variance, Multi-Seed Ensembling, Neural Reliability MLP, and Multi-Signal Reliability Fusion across predictive uncertainty, evidence retrieval, spatial proximity, LoRA-NLI support, and image/OCR quality.
3. **Conformal Risk-Controlled 3-Way Policy (`ANSWER / REVIEW / ABSTAIN`)**: Uses Split Conformal Risk Control on held-out calibration folds to select risk-bounded decision thresholds $\hat{\tau}_{\text{high}}(\alpha)$ guaranteeing unsupported hallucination risk $\le \alpha$, alongside `REVIEW` triage and `ABSTAIN`.
4. **Multi-Dataset In-Domain & Zero-Shot OOD Evaluation**: Evaluates strict zero-leakage performance on **FUNSD**, **CORD**, and **DUDE / VRD-UQA-style unanswerable queries** with paired bootstrap 95% confidence intervals and CPU efficiency profiling.
