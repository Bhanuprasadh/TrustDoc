# TrustDoc — Unified Development Roadmap

This document is the single source of truth for project phases and milestones.  
Status legend: `[x]` completed, `[-]` partially completed / in progress, `[ ]` pending.

## Milestone Map

| Milestone | Scope | Phase(s) | Status |
|---|---|---|---|
| **M1** | Repository, tooling, and initial audit | Phase 0 | `[x]` |
| **M2** | Literature review & research gap locking | Continuous / M2 | `[x]` |
| **M3** | Dataset validation, splits, EDA & tabular feature pipeline | Phase 1 | `[x]` |
| **M4** | Scratch ANN, PyTorch equivalence & classical baselines | Phase 2–3 | `[x]` |
| **M5** | Document preprocessing, OCR & NLP/layout-aware understanding | Phase 4–5 | `[x]` |
| **M6** | Evidence retrieval & grounding | Phase 6 | `[x]` |
| **M7** | Document question answering (extractive/generative) | Phase 7 | `[x]` |
| **M8** | Evidence alignment & claim verification | Phase 8 | `[x]` |
| **M9** | Uncertainty estimation, calibration & selective answering | Phase 9 | `[x]` |
| **M10** | Robustness & out-of-distribution evaluation | Phase 9 / 12 | `[x]` |
| **M11** | Resource-efficient optimization & profiling | Phase 10 | `[x]` |
| **M12** | Integrated end-to-end TrustDoc system & demo app | Phase 11 | `[x]` |
| **M13** | Comprehensive ablations, research paper & M.Tech thesis | Phase 12–14 | `[x]` |

## Detailed Phase Checklist

- [x] **Phase 0 — Initialization and research foundation** (`uv`, `pytest`, `ruff`, `mypy`, Git/GitHub, initial research docs).
- [x] **Phase 1 — FUNSD dataset exploration & preprocessing** (SHA256 verification, structural validation, 119/30/50 split, 20-feature extraction, train-only Z-score scaling, EDA figures).
- [x] **Phase 2 — ANN implementation from scratch** (`NumpyMLP` 20-64-32-4, numerical gradient check max rel error `1.12e-10`, `FUNSD-NUMPY-MLP-001` baseline + reliability plots).
- [x] **Phase 3 — PyTorch MLP and classification baselines** (`TorchMLP` NumPy equivalence, `FUNSD-TORCH-MLP-001`, `FUNSD-TORCH-MLP-WEIGHTED-001`, `FUNSD-LOGREG-001`, `FUNSD-RF-001`).
- [x] **Phase 3b (Hygiene) — Shared evaluation module & multi-seed support** (`trustdoc.schemas`, `trustdoc.evaluation`, refactored scripts, and 5-seed baseline suite).
- [x] **Phase 4 — Document preprocessing and OCR** (`RapidOCRExtractor`, image quality metrics, synthetic degradation helpers, OCR-vs-FUNSD evaluation, cached train/val OCR JSONs).
- [x] **Phase 5 — Layout and multimodal understanding** (5-seed spatial MLP, DistilBERT text-only, LayoutLMv3 blank-image & multimodal oracle, and cached RapidOCR degradation evaluation).
- [x] **Phase 6 — Evidence retrieval** (`BM25`, `TF-IDF char`, `Dense MiniLM`, spatial neighbor expansion, `Recall@K` / `MRR` / `Evidence IoU` on oracle & RapidOCR).
- [x] **Phase 7 — Document question answering** (`651`-query FUNSD answerable+unanswerable benchmark, `RoBERTa-SQuAD2` and `LayoutLM-DocQA` baselines, `EM`/`F1`/`ANLS`/Unsupported Answer Rate).
- [x] **Phase 8 — Evidence alignment and verification** (question/answer region grounding, directional spatial proximity, and `nli-deberta-v3-small` consistency verification in `src/trustdoc/verification/`).
- [x] **Phase 9 — Uncertainty, calibration, selective answering & OOD robustness** (OOF Temperature Scaling, `MultiSignalReliabilityEstimator`, 3-way `ANSWER/REVIEW/ABSTAIN` policy, matched-coverage `AURC`, and synthetic scan degradation benchmarks in `src/trustdoc/core/`).
- [x] **Phase 10 — Resource-efficient optimization** (pure-PyTorch `LoRA` with exact weight merging, 0.23–0.24% trainable parameters, and stage-by-stage Apple Silicon latency profiling).
- [x] **Phase 11 — Application development** (`TrustDocPipeline` in `src/trustdoc/pipeline.py`, `trustdoc` CLI + evidence overlay renderer, and integration test suite in `tests/integration/`).
- [x] **Phase 12 — Comparative experiments, locked held-out test evaluation & error analysis** (`FUNSD-FINAL-TEST-001` on all 50 official test docs, `898` QA queries, and qualitative failure analysis).
- [x] **Phase 13 — Thesis and research manuscript** ([manuscript.md](file:///Users/bhanuprasadh/Desktop/KLU-M_Tech/1-2/DL-NLP/trustworthy_ai/research/paper/manuscript.md), [manuscript.tex](file:///Users/bhanuprasadh/Desktop/KLU-M_Tech/1-2/DL-NLP/trustworthy_ai/research/paper/manuscript.tex), [thesis.md](file:///Users/bhanuprasadh/Desktop/KLU-M_Tech/1-2/DL-NLP/trustworthy_ai/research/thesis/thesis.md)).
- [x] **Phase 14 — Full-stack application & reproducibility verification** (FastAPI + React/TypeScript workbench, SQLite/PostgreSQL persistence, locked zero-leakage verification).
- [x] **Phase 15 — Structure-aware LoRA-NLI, Deep Uncertainty, Conformal Risk Control & Zero-Shot OOD Transfer** (`TRUSTDOC-LORA-NLI-001`, `TRUSTDOC-CONFORMAL-OOD-001`, `CORD-v2` + `DocVQA` zero-shot OOD benchmarks, publication figures, and ACL/EMNLP LaTeX manuscript).
- [x] **Phase 16 — Multi-Genre LoRA-NLI, Residual Skip Ensembles & Shift-Weighted Conformal Risk Control** (`TRUSTDOC-LORA-NLI-MG-001`, `TRUSTDOC-MULTIGENRE-OOD-001`, elimination of DocVQA/CORD cross-genre ECE drift, Weighted Split CRC covariate shift bounds, Figure 4, and full [thesis.md](file:///Users/bhanuprasadh/Desktop/KLU-M_Tech/1-2/DL-NLP/trustworthy_ai/research/thesis/thesis.md) + live app sync).

## Continuous Activities

- Literature review maintenance (`research/literature_review/papers.csv` and `notes.md`).
- Reproducibility, unit/integration testing, error analysis (`research/error_analysis/`), and documentation updates.
