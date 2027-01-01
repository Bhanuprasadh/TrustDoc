# Changelog

## Version 0.1.0 — Research Foundation

### Added

- Python 3.11 development environment.
- uv dependency management.
- Modular project structure.
- Foundational scientific computing dependencies.
- Five environment validation tests.
- Research objectives and preliminary hypotheses.
- Experimental evaluation protocol.
- Literature database containing 14 candidate papers.
- Preliminary research gap analysis.

### Validation

- Five environment tests passed.
- Ruff checks passed.
- Dependency compatibility verified.

### Limitations

- Research novelty has not been established.
- No AI models have been trained.
- No scientific performance results have been generated


## Phase 2 — NumPy Neural Network Baseline

- Implemented a 3556-parameter MLP from scratch.
- Implemented stable softmax and cross-entropy.
- Implemented He and Xavier initialization.
- Implemented manual backpropagation and mini-batch SGD.
- Verified all parameter gradients numerically.
- Established a majority-class baseline.
- Achieved 72.05% validation accuracy and 0.622311 macro F1.
- Implemented checkpoint restoration and evaluation.
- Generated classification and reliability visualizations.
- Evaluated calibration and selective prediction.
- Documented experiment FUNSD-NUMPY-MLP-001.
- Passed all 93 unit tests.
- Preserved the official held-out test split.


## Phase 3 — PyTorch MLP, Class Weighting & Classical Baselines

- Added PyTorch `TorchMLP` (`20 -> 64 -> 32 -> 4`) with NumPy weight transfer and verified numerical equivalence across forward pass, cross-entropy loss, gradients, and SGD updates.
- Implemented inverse-frequency balanced class weighting (`FUNSD-TORCH-MLP-WEIGHTED-001`) and observed recall-precision / calibration trade-offs (`macro recall` rose from `0.5863` to `0.6212`, while `macro F1` dropped from `0.6223` to `0.6066` and `ECE` rose from `0.0305` to `0.0578`).
- Implemented classical tabular baselines (`LogisticRegression` and `RandomForestClassifier`) on the identical standardized 20-feature split (`FUNSD-LOGREG-001`, `FUNSD-RF-001`).
- Unified project status, roadmap, architecture, experiment log, research decisions, and agent instructions under `AGENTS.md` and `docs/`.
- Resolved static typing issues (`mypy src` passing with 0 errors) alongside `ruff check .` and all 146 unit tests.

## Phase 3b — Shared Evaluation Architecture & Multi-Seed Baselines

- Created `src/trustdoc/schemas/` (`ClassificationMetrics`, `ReliabilityMetrics`, `SeedAggregate`, `DecisionOutcome`).
- Extracted reusable evaluation, calibration (ECE, Brier, NLL), selective prediction (risk-coverage, AURC, matched-coverage risk), plotting, reporting, and multi-seed aggregation into `src/trustdoc/evaluation/`.
- Refactored `scripts/15_evaluate_numpy_mlp.py`, `scripts/16_analyze_reliability.py`, and `scripts/21_train_classical_baselines.py` to use `trustdoc.evaluation`.
- Executed 5-seed (`42, 123, 456, 789, 1024`) baseline evaluation (`scripts/22_run_multiseed_baselines.py`) across Logistic Regression, Random Forest, PyTorch MLP, and weighted PyTorch MLP.
- Expanded unit test suite to 157 passing tests (`tests/unit/test_evaluation.py`, `tests/unit/test_schemas.py`).

## Milestone M2 — Systematic Literature Review & Research Gap Locking

- Reviewed and verified metadata, methodologies, datasets, metrics, findings, and limitations for all 14 core papers (`P001`–`P014`, 2017–2026) in `research/literature_review/papers.csv` and `research/literature_review/notes.md`.
- Locked the TrustDoc research gap (`research/research_gap/gap_analysis.md`, `RD-0005`): lightweight, Apple-Silicon-compatible multi-signal reliability estimation and 3-way selective answering (`ANSWER / REVIEW / ABSTAIN`) fusing predictive uncertainty, evidence relevance/sufficiency, consistency, and document/OCR quality.
- Refined research hypotheses (`H1`–`H4`) and validation requirements in `research/hypotheses/hypotheses.md`.

## Phase 4 — Document Preprocessing, Image Quality & RapidOCR Baseline

- Added `rapidocr-onnxruntime` (`onnxruntime`, `opencv-python`, `shapely`) for self-contained Apple Silicon OCR without external system binaries.
- Added document/OCR schemas (`BoundingBox`, `OCRLine`, `DocumentQualityMetrics`, `OCRDocumentResult`) in `src/trustdoc/schemas/document.py`.
- Implemented image quality metrics (`laplacian_variance`, `mean_intensity`, `contrast_std`, `foreground_ratio`) and deterministic synthetic degradation utilities in `src/trustdoc/preprocessing/quality.py`.
- Implemented `RapidOCRExtractor`, reading-order sorting, and OCR-vs-FUNSD alignment/ANLS evaluation in `src/trustdoc/ocr/`.
- Extracted and cached OCR for `119` train (`0.9611` entity recall, `0.7857` ANLS) and `30` validation (`0.9457` entity recall, `0.8052` ANLS, `0.4059` exact match despite `0.9516` mean OCR confidence) documents while keeping the `50` test documents untouched.
- Expanded unit tests to 162 passing tests (`tests/unit/test_preprocessing_and_ocr.py`).

## Phase 5 — NLP & Layout-Aware Modality Ablations + OCR Degradation

- Added `transformers==5.27.1` and built `src/trustdoc/datasets/funsd_entities.py` and `src/trustdoc/models/transformers/` with sliding-window chunking (`max_subwords=470`, `overlap=32`) and entity-level logit pooling across all 1,517 validation entities.
- Executed controlled `H1` modality ablations (`scripts/24_run_modality_ablations.py`):
  - Spatial-Only MLP (`FUNSD-SPATIAL-MLP-001`): `0.5076 ± 0.0036` 5-seed Macro F1 (`AURC 0.2788`).
  - Text-Only DistilBERT (`FUNSD-TEXT-ONLY-DISTILBERT-001`): `0.6617` Macro F1, `0.1268` AURC, severe overconfidence (`ECE 0.1284`, `158` high-confidence errors).
  - LayoutLMv3 blank-image (`FUNSD-LAYOUTLMV3-NOIMG-001`): `0.7800` Macro F1, `0.8438` Acc, `0.0518` AURC.
  - LayoutLMv3 multimodal oracle (`FUNSD-LAYOUTLMV3-ORACLE-001`): `0.7704` Macro F1, `0.8392` Acc, `0.0609` AURC.
  - LayoutLMv3 + cached RapidOCR (`FUNSD-LAYOUTLMV3-OCR-001`): `0.7312` Macro F1 (`-0.0392`), `0.7818` Acc (`-5.74%`), `ECE 0.0945` (`+43%`), `AURC 0.0994` (`+63%`).
- Expanded unit tests to 165 passing tests (`tests/unit/test_funsd_entities_and_transformers.py`).

## Phase 6–7 — Evidence Retrieval & Document QA Baselines

- Added QA schemas (`DocumentRegion`, `QAExample`, `RetrievedRegion`, `QAPrediction`) in `src/trustdoc/schemas/qa.py`.
- Implemented BM25, character n-gram TF-IDF, dense `all-MiniLM-L6-v2` retrieval, and directional spatial neighbor expansion in `src/trustdoc/retrieval/`.
- Built a deterministic 651-query FUNSD validation QA benchmark (`423` answerable `question -> answer` pairs + `228` cross-document unanswerable queries) and implemented `ExtractiveQABaseline` (`deepset/roberta-base-squad2`) and `LayoutLMDocQABaseline` (`impira/layoutlm-document-qa`) in `src/trustdoc/qa/`.
- Demonstrated that spatial neighbor expansion raises oracle `Recall@5` from `0.2080` to `0.3853` (`0.3759` on RapidOCR), and exposed the core accuracy-vs-hallucination paradox (`LayoutLM-DocQA` full-page reaches `0.6065` ANLS but exhibits a `63.60%` unsupported answer rate on unanswerable queries).
- Expanded unit tests to 168 passing tests (`tests/unit/test_retrieval_and_qa.py`).

## Phase 8–9 — Evidence Verification, Calibration, Selective Answering & Robustness

- Added verification and reliability schemas (`VerificationSignals`, `TrustDecisionRecord`) in `src/trustdoc/schemas/trustworthiness.py`.
- Implemented question/answer spatial-lexical grounding and `NLIVerifier` (`cross-encoder/nli-deberta-v3-small`) in `src/trustdoc/verification/`.
- Implemented `TemperatureScaler`, predictive uncertainty metrics, `MultiSignalReliabilityEstimator` with 5-fold document `GroupKFold`, and 3-way `ANSWER / REVIEW / ABSTAIN` policy in `src/trustdoc/core/`.
- Executed `TRUSTDOC-VERIFICATION-SELECTIVE-001` (`scripts/26_run_trustdoc_verification_and_calibration.py`):
  - Oracle selective QA: `ECE 0.3188 → 0.0339`, `AURC 0.3291 → 0.3186`, `AUROC 0.8957 → 0.9929`, `Unsupported @ 50% Cov 13.60% → 0.00%`.
  - RapidOCR selective QA: `ECE 0.3673 → 0.0281`, `AUROC 0.8643 → 0.9517`, `Unsupported @ 50% Cov 17.54% → 3.51%`.
  - Entity OOF Temperature Scaling: `ECE 0.0679 → 0.0289` (`-57%`), high-confidence errors `71 → 47`.
  - Synthetic scan degradation benchmark (`blur`, `gaussian_noise`, `downscale`) showing sharpness/OCR confidence collapse tracking accuracy & calibration failure.
- Expanded unit tests to 171 passing tests (`tests/unit/test_verification_and_core.py`).

## Phase 10–11 — LoRA Optimization, End-to-End TrustDocPipeline & CLI Demo

- Implemented pure-PyTorch `LoRALinear`, weight-merging (`merge_all_lora_weights`), and parameter efficiency helpers in `src/trustdoc/models/transformers/lora.py`.
- Executed `FUNSD-EFFICIENCY-LORA-001` (`scripts/27_run_efficiency_and_lora.py`): `LoRA (r=8)` reduced trainable parameters to `0.23%` (DistilBERT) and `0.24%` (LayoutLMv3), cut LayoutLMv3 CPU training time by `25%`, merged with `<= 6e-6` output diff, and regularized calibration (`DistilBERT` ECE `0.1284 → 0.0242`).
- Implemented `TrustDocPipeline` + `render_evidence_overlay` in `src/trustdoc/pipeline.py`, `trustdoc` CLI entrypoint in `src/trustdoc/cli.py`, demo wrapper `scripts/28_demo_trustdoc.py`, and integration tests in `tests/integration/test_end_to_end_pipeline.py`.
- Persisted fitted RapidOCR reliability estimator to `artifacts/models/trustdoc_reliability_rapidocr.joblib`.


## Phase 12 — Locked Held-Out FUNSD Test Evaluation & Error Analysis (`FUNSD-FINAL-TEST-001`)

- Extracted `extract_verification_signals_batch` into `src/trustdoc/verification/evidence.py`.
- Created [funsd_final_test.yaml](file:///Users/bhanuprasadh/Desktop/KLU-M_Tech/1-2/DL-NLP/trustworthy_ai/configs/experiments/funsd_final_test.yaml) and [29_run_final_test_evaluation.py](file:///Users/bhanuprasadh/Desktop/KLU-M_Tech/1-2/DL-NLP/trustworthy_ai/scripts/29_run_final_test_evaluation.py) to run a one-time zero-leakage evaluation across all 50 official FUNSD held-out test documents (`2,332` entities, `898` QA queries).
- Verified generalizability across entity classification (`LayoutLMv3` Oracle `0.7923` F1 -> `0.0266` temp-scaled ECE; `LayoutLMv3 + RapidOCR` `0.7335` F1 -> `0.0362` temp-scaled ECE), RapidOCR (`95.07%` recall, `0.7668` ANLS, `34.45%` exact match), retrieval (`0.4675` Oracle R@5), QA (`0.5648` Oracle / `0.4414` RapidOCR ANLS), and frozen `TrustDoc` selective answering (`0.0154` Oracle / `0.0275` RapidOCR ECE; `0.9864` / `0.9050` AUROC; RapidOCR `ANSWER` bucket `74.18%` precision with `0.55%` unanswerable leak).
- Authored case-level diagnostic analysis in `research/error_analysis/funsd_test_error_analysis.md`.


## Phase 13–14 — Research Manuscript, M.Tech Thesis & Final Project Completion

- Authored complete peer-reviewed-format research manuscript in [manuscript.md](file:///Users/bhanuprasadh/Desktop/KLU-M_Tech/1-2/DL-NLP/trustworthy_ai/research/paper/manuscript.md) covering Abstract, Introduction, Related Work (`P001`–`P014`), Research Gap, Methodology, Architecture, Mathematical Formulation, Experimental Setup, Validation & Locked Held-Out Test Results, Ablations, Error Analysis, Limitations, Conclusion, and References.
- Authored complete 8-chapter M.Tech thesis in [thesis.md](file:///Users/bhanuprasadh/Desktop/KLU-M_Tech/1-2/DL-NLP/trustworthy_ai/research/thesis/thesis.md) covering the full theoretical, engineering, experimental, and diagnostic arc (`M1`–`M13`).
- Updated [README.md](file:///Users/bhanuprasadh/Desktop/KLU-M_Tech/1-2/DL-NLP/trustworthy_ai/README.md), [ARCHITECTURE.md](file:///Users/bhanuprasadh/Desktop/KLU-M_Tech/1-2/DL-NLP/trustworthy_ai/docs/ARCHITECTURE.md), [ROADMAP.md](file:///Users/bhanuprasadh/Desktop/KLU-M_Tech/1-2/DL-NLP/trustworthy_ai/docs/ROADMAP.md), [PROJECT_STATUS.md](file:///Users/bhanuprasadh/Desktop/KLU-M_Tech/1-2/DL-NLP/trustworthy_ai/docs/PROJECT_STATUS.md), and [NEXT_STEPS.md](file:///Users/bhanuprasadh/Desktop/KLU-M_Tech/1-2/DL-NLP/trustworthy_ai/docs/NEXT_STEPS.md) to reflect final project completion.


## Full-Stack Web Application — FastAPI Backend & React/TypeScript Studio

- **PDF Ingestion & Database Persistence**: Added multi-page PDF rendering via `pypdfium2` ([pdf.py](file:///Users/bhanuprasadh/Desktop/KLU-M_Tech/1-2/DL-NLP/trustworthy_ai/src/trustdoc/preprocessing/pdf.py)) and SQLAlchemy 2.0 ORM ([models.py](file:///Users/bhanuprasadh/Desktop/KLU-M_Tech/1-2/DL-NLP/trustworthy_ai/src/trustdoc/db/models.py), [session.py](file:///Users/bhanuprasadh/Desktop/KLU-M_Tech/1-2/DL-NLP/trustworthy_ai/src/trustdoc/db/session.py)) with zero-config SQLite default and `TRUSTDOC_DATABASE_URL` PostgreSQL support.
- **Decoupled Service Layer & FastAPI API**: Implemented `InferenceService`, `DocumentService`, and `EvaluationService` in `src/trustdoc/services/`, Pydantic API contracts in `src/trustdoc/schemas/api.py`, and REST routes in `src/trustdoc/api/` (`trustdoc-api` CLI entrypoint), verified by [test_api_contracts.py](file:///Users/bhanuprasadh/Desktop/KLU-M_Tech/1-2/DL-NLP/trustworthy_ai/tests/integration/test_api_contracts.py).
- **React + TypeScript + Vite + Tailwind + shadcn/ui Frontend (`frontend/`)**: Built the interactive multi-page PDF/image OCR & evidence bounding-box canvas (`DocumentCanvas`), 14-signal trust inspector & threshold controls (`TrustInspector`), PDF/image upload queue (`DocumentSidebar`), and interactive Recharts experiment & error-analysis lab (`EvaluationDashboard`).