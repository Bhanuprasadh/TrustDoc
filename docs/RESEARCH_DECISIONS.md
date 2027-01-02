# TrustDoc — Research Decisions

## RD-0001: FUNSD Split Policy & Oracle Tabular Baseline First
- **Status**: Accepted
- **Context**: FUNSD provides 149 training and 50 testing documents with no official validation split.
- **Decision**: Partition the 149 training documents into 119 train and 30 validation documents (`seed=42`) while isolating the 50 test documents strictly for final evaluation. Fit standardization strictly on the 119 training documents. Establish oracle-input (ground-truth text/boxes) tabular baselines first before introducing OCR and Transformers.
- **Rationale**: Prevents test leakage, provides fast deterministic sanity checks on Apple Silicon, and establishes a clear lower/upper bound on surface features before adding semantic/layout models.

## RD-0002: Pure NumPy MLP with Numerical Gradient Verification Before PyTorch
- **Status**: Accepted
- **Context**: Trustworthiness research requires exact understanding and control over logits, gradients, loss scaling, and calibration behavior.
- **Decision**: Implement `NumpyMLP` from scratch, verify all parameter gradients numerically (`max_rel_error <= 1e-6`; observed `1.12e-10`), and verify `TorchMLP` against `NumpyMLP` via parameter transfer before scaling to deep models.
- **Rationale**: Eliminates silent framework bugs and establishes deterministic baselines.

## RD-0003: Inverse-Frequency Class Weighting Retained Only as an Experimental Variant
- **Status**: Accepted
- **Context**: FUNSD classes are imbalanced (`Header`: 335, `Question`: 2,574, `Answer`: 2,278, `Other`: 707 in train).
- **Decision**: Tested inverse-frequency balanced cross-entropy (`FUNSD-TORCH-MLP-WEIGHTED-001`). Do not adopt as the default loss because it degraded macro F1 (`0.6223` → `0.6066`) and calibration (`ECE`: `0.0305` → `0.0578`, `Brier`: `0.4069` → `0.4485`). Keep unweighted loss as primary baseline and investigate focal loss / post-hoc calibration separately.

## RD-0004: Unified Documentation Layout under `AGENTS.md` and `docs/`
- **Status**: Accepted
- **Context**: Root `ROADMAP.md` / `RESEARCH.md` and `docs/` subdirectories had overlapping or empty placeholders.
- **Decision**: Consolidate live operational tracking into `AGENTS.md` and `docs/{PROJECT_STATUS,ROADMAP,ARCHITECTURE,EXPERIMENT_LOG,RESEARCH_DECISIONS,NEXT_STEPS}.md`, while preserving `RESEARCH.md` and `research/` for research artifacts, hypotheses, literature review, and publication manuscripts.

## RD-0005: Literature-Locked Research Gap & Two-Track Benchmark Strategy
- **Status**: Accepted (`2027-01-01`)
- **Context**: Systematic review of `P001`–`P014` (`papers.csv`) showed that recent 2025–2026 benchmarks (`MMDocRAG`, `AbstentionBench`, `DocScope`, `DocAttriBench`, `VRD-UQA`, `M3Grounder`) study grounding or unanswerability separately using heavy VLMs, while calibration (`Guo et al.`) and selective QA (`Kamath et al.`) omit document-quality and evidence-sufficiency signals.
- **Decision**: Lock TrustDoc's core research contribution as a **resource-efficient, multi-signal calibrated reliability estimator and 3-way selective policy (`ANSWER / REVIEW / ABSTAIN`)** fusing predictive uncertainty, evidence relevance/sufficiency, answer-evidence consistency, and document/OCR quality. Evaluate across two progressive tracks:
  1. **Track 1 (FUNSD)**: Form entity classification, key-value relation extraction, OCR-vs-oracle ablation, and synthetic noise degradation.
  2. **Track 2 (Document QA + Unanswerable)**: Grounded Document QA (e.g., DocVQA validation/subsplits + layout/entity-perturbed unanswerable queries inspired by `VRD-UQA`) evaluated with `ANLS`, `EM`, `AURC`, `ECE`, `Brier`, and Apple Silicon latency/memory.
- **Rationale**: Bridges the gap between structured form understanding (already validated in Phase 1–3) and verifiable, abstention-capable Document QA within local Apple Silicon compute constraints.

## RD-0006: Self-Contained RapidOCR (`rapidocr-onnxruntime`) for Document OCR
- **Status**: Accepted (`2027-01-01`)
- **Context**: `tesseract` is not installed on the local environment and relying on external system binaries complicates reproducibility across `uv sync` environments.
- **Decision**: Adopt `rapidocr-onnxruntime` (PP-OCR ONNX models + OpenCV) inside `src/trustdoc/ocr/` paired with deterministic image-quality metrics (`laplacian_variance`, `mean_intensity`, `contrast_std`, `foreground_ratio`) and synthetic degradation helpers in `src/trustdoc/preprocessing/`.
- **Rationale**: Pure `uv` wheel installation, fast Apple Silicon CPU inference (`~1.1–1.2s/page`), and native line-level confidence scores + polygons needed for downstream reliability fusion.

## RD-0007: Whole-Document Chunking & CPU Fallback for LayoutLMv3 on Apple M1
- **Status**: Accepted (`2027-01-01`)
- **Context**: Many FUNSD forms exceed 512 subwords, and `microsoft/layoutlmv3-base` (125M params + 197 ViT patch tokens) triggered `kIOGPUCommandBufferCallbackErrorOutOfMemory` on Apple M1 MPS even at `batch_size=1` during training.
- **Decision**: (1) Use sliding-window word chunking with left-context overlap (`max_subwords=470`, `overlap=32`) and entity-level logit pooling so 100% of validation entities (`N=1,517`) are evaluated without truncation; (2) run `DistilBERT` on MPS and `LayoutLMv3` on Apple Silicon CPU (`batch_size=4`), documenting the memory/latency envelope for `H4`.
- **Rationale**: Ensures zero dropped entities, reproducible apples-to-apples comparisons against tabular baselines, and empirical hardware grounding for lightweight `LoRA`/distillation optimization in Phase 10.

## RD-0008: FUNSD Key-Value QA + Cross-Document Unanswerable Evaluation Track
- **Status**: Accepted (`2027-01-01`)
- **Context**: `FUNSD` provides 555 raw `question -> answer` links across the 30 validation documents (`423` clean distinct QA items after filtering 1-char noise), while standard DocVQA lacks unanswerable queries and requires separate gated download.
- **Decision**: Construct a deterministic FUNSD Document QA benchmark (`423` answerable + `228` cross-document unanswerable queries where the target document contains neither the question key nor its terms) and evaluate both text-only (`RoBERTa-SQuAD2`) and layout-aware (`impira/layoutlm-document-qa`) baselines over retrieved and full-page oracle/RapidOCR context.
- **Rationale**: Exposes both the spatial-retrieval challenge on forms and the severe hallucination gap (`63.60%` unsupported rate on `LayoutLM-DocQA` full-page) needed to rigorously test Phase 8–9 evidence verification and calibrated selective answering.

## RD-0009: 5-Fold Document-Grouped Out-of-Fold Calibration & 5-Group Reliability Fusion
- **Status**: Accepted (`2027-01-01`)
- **Context**: `FUNSD` validation has 30 documents (`651` QA queries). Fitting reliability estimators or Temperature Scaling on the same documents evaluated would leak document-level layout/vocabulary patterns.
- **Decision**: Evaluate all reliability estimators and Temperature Scalers via **5-fold `GroupKFold` grouped by `document_id`**, fusing 5 interpretable signal groups (`base_uncertainty`, `evidence_relevance`, `spatial_grounding`, `nli_consistency`, `document_quality`) in a regularized logistic estimator driving a 3-way `ANSWER / REVIEW / ABSTAIN` policy (`tau_low=0.35`, `tau_high=0.65`).
- **Rationale**: Zero document leakage, interpretable coefficients, `0.9517–0.9929` unanswerable detection AUROC, `0.0281–0.0339` ECE, and `0.00%–3.51%` unsupported answer rates at 50% coverage.

## RD-0010: Pure-PyTorch Mergeable LoRA & Unified `TrustDocPipeline` Inference
- **Status**: Accepted (`2027-01-01`)
- **Context**: `LayoutLMv3` full fine-tuning requires updating 125M parameters (`~1,257s` CPU, high optimizer state memory), and the system needs a single reproducible inference entrypoint (`CLI` + Python API) returning calibrated 3-way decisions with bounding-box traceability.
- **Decision**: Implement self-contained `LoRALinear` (`merge_weights()` for zero-overhead deployment) in `src/trustdoc/models/transformers/lora.py` without extra `peft` dependencies, and unify OCR, QA, grounding, NLI, and `MultiSignalReliabilityEstimator` inside `TrustDocPipeline` (`src/trustdoc/pipeline.py`) + `trustdoc` CLI (`src/trustdoc/cli.py`).
- **Rationale**: Cuts trainable parameters by >420x (`0.23%–0.24%`), improves Transformer calibration (`ECE` `0.1284 → 0.0242` on DistilBERT), and provides verifiable end-to-end inference in `~1.6–2.6s` per document on Apple Silicon CPU.


## RD-0011: Deep Learning & Multi-Dataset Publication Upgrade (`WP1`–`WP5`)
- **Status**: Accepted (`2027-01-02`)
- **Context**: `FUNSD-FINAL-TEST-001` exposed three scientific barriers to top-venue NLP/AI publication (`ACL/EMNLP Findings`, `ICDAR`, `AAAI`): (1) `471` `weak_nli_evidence_support` flags & `42` false abstentions caused by flat `" | "` NLI serialization over unfinetuned `nli-deberta-v3-small`, capping RapidOCR `ANSWER` coverage at `20.27%`; (2) fixed heuristic cutoffs (`0.35 / 0.65`) and linear meta-scoring without deep uncertainty baselines (MC Dropout / Ensembles / Neural Reliability) or formal **Conformal Risk Control (`P020`)** guarantees; (3) single-dataset `FUNSD`-only evaluation without cross-domain OOD shift (`CORD` receipts, `DUDE` multi-domain unanswerable documents).
- **Decision**: Upgrade TrustDoc along five zero-cost, CPU-feasible packages: (1) expand systematic literature review (`P001`–`P023`) centered on *"How can deep learning systems understand documents while providing reliable, calibrated and evidence-supported predictions?"*; (2) add `CORD` and `DUDE` public evaluation splits; (3) build structure-aware spatial NLI linearization + LoRA-adapted verifier; (4) benchmark MC Dropout, Deep Ensembles, Neural Reliability, and Split Conformal Risk Control with paired bootstrap CIs & significance tests; (5) produce an anonymized double-blind ACL-style LaTeX manuscript (`research/paper/manuscript.tex` + `references.bib`).
- **Rationale**: Directly solves the empirical failure modes observed in error analysis, adds formal theoretical risk guarantees and zero-shot OOD proof, and prepares the paper for peer review without external API spend or personal data exposure.


## RD-0012: Multi-Genre LoRA-NLI, Residual Skip Ensembles & Shift-Weighted Conformal Risk Control
- **Status**: Accepted (`2027-01-02`)
- **Context**: `TRUSTDOC-CONFORMAL-OOD-001` revealed two residual OOD weaknesses: (1) single-genre FUNSD LoRA-NLI overfit to form layouts, increasing DocVQA OOD ECE (`0.2206 -> 0.2654`) vs. unfinetuned NLI; (2) unregularized neural ensembles collapsed toward extreme low probabilities under shift (`ECE = 0.3924–0.3947`) and standard unweighted Split CRC violated $\alpha=0.05$ bounds under DocVQA covariate shift.
- **Decision**: (1) Train a compute-matched Multi-Genre rank-8 LoRA-NLI verifier (`0.1054%` params, `2,235` balanced pairs) mixing FUNSD forms (`119` train), disjoint `CORD-val` (`100` receipts), and disjoint `DocVQA-train` (`150` docs) while keeping all test sets untouched; (2) add linear skip connections (`W_skip x + 0.5 tanh(MLP(x))`) + label smoothing (`0.03`) to `NeuralReliabilityEstimator`; (3) add `WeightedConformalRiskController` (`P024`, Tibshirani et al. 2019) estimating density ratios from strictly unlabeled calibration vs. target verification features; (4) route `InferenceService` to `trustdoc_reliability_rapidocr_v3.joblib` + `lora_nli_verifier_multigenre`.
- **Rationale**: Eliminates cross-genre ECE drift (`0.1952 -> 0.0548` CORD; `0.2654 -> 0.0944` DocVQA; `0.0261` FUNSD test), cuts valid-answer false NLI rejections up to `64%`, and restores $\alpha=0.05$ DocVQA conformal safety (`0.1461 -> 0.0000`) with zero target labels.
