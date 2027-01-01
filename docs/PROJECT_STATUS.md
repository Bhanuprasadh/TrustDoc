# TrustDoc — Project Status

**Last Updated:** 2027-01-01  
**Active Branch:** `main`  
**Overall Stage:** Milestone M6–M7 / Phase 6–7 Complete (Evidence Retrieval & Document QA Baselines Done; Phase 8–9 Trustworthiness Core Next)

## Verification Health

| Check | Command | Status | Scope |
|---|---|---|---|
| Unit Tests | `uv run pytest -v` | Passing (168/168) | `tests/unit/` (22 files) |
| Integration Tests | — | Not started | `tests/integration/` empty |
| Linter | `uv run ruff check .` | Passing | Full repo |
| Type Checker | `uv run mypy src` | Passing (0 errors) | 50 source files |

## Dataset & Split Status

- **Dataset**: Original FUNSD 2019 (`data/raw/funsd/dataset`), SHA256 verified (`docs/datasets/funsd.sha256`).
- **Splits (`configs/datasets/funsd_splits.json`, seed `42`)**:
  - Train: `119` documents (`5,894` entities)
  - Validation: `30` documents (`1,517` entities)
  - Held-out Test: `50` documents (strictly untouched)
- **Processed Features (`data/processed/funsd/`)**: 20 handcrafted spatial + surface text features (`float32`), Z-score standardized using training statistics only.
- **Limitation**: Current experiments use oracle ground-truth text and bounding boxes on entity classification only; no OCR, entity linking, or QA dataset is integrated yet.

## Implemented Capabilities

1. FUNSD dataset loader and structural annotation validator (`src/trustdoc/datasets/`).
2. 20-feature entity extractor (`src/trustdoc/features/entity_features.py`).
3. NumPy MLP (`20 -> 64 -> 32 -> 4`) with numerical gradient verification (`src/trustdoc/models/numpy_nn/`).
4. PyTorch MLP with verified NumPy parameter/gradient/SGD equivalence and optional inverse-frequency class weighting (`src/trustdoc/models/torch_nn/`).
5. Classical baselines (`LogisticRegression`, `RandomForestClassifier`) (`src/trustdoc/models/classical/`).
6. Shared Pydantic schemas and reusable evaluation, calibration (ECE, Brier, NLL), selective prediction (risk-coverage, AURC), plotting, and multi-seed aggregation modules (`src/trustdoc/schemas/`, `src/trustdoc/evaluation/`), plus 5-seed baseline benchmark (`scripts/22_run_multiseed_baselines.py`).
7. Systematic literature review of 14 core papers (`P001`–`P014` in `research/literature_review/papers.csv` and `notes.md`) and locked research gap (`research/research_gap/gap_analysis.md`, `RD-0005`).
8. Document image quality & synthetic degradation (`src/trustdoc/preprocessing/`), self-contained `RapidOCRExtractor` (`src/trustdoc/ocr/`), cached FUNSD train/val OCR (`data/processed/funsd_ocr/`), and OCR-vs-FUNSD ground-truth evaluation (`FUNSD-OCR-001`).
9. Controlled NLP & layout modality pipeline (`src/trustdoc/datasets/funsd_entities.py`, `src/trustdoc/models/transformers/`): Spatial-Only MLP (`0.5096` F1), Text-Only DistilBERT (`0.6617` F1), LayoutLMv3 blank-image (`0.7800` F1), LayoutLMv3 multimodal oracle (`0.7704` F1), and LayoutLMv3 + RapidOCR (`0.7312` F1, `AURC 0.0994`).
10. Evidence retrieval (`src/trustdoc/retrieval/`: BM25, TF-IDF char n-gram, Dense MiniLM, spatial neighbor expansion) and Document QA (`src/trustdoc/qa/`: 651-query FUNSD answerable+unanswerable benchmark, `RoBERTa-SQuAD2` and `LayoutLM-DocQA` baselines; `0.6065` full-page ANLS vs `63.60%` unsupported rate).

## Active Blockers & Gaps

- **Shared Validation/Calibration Split**: Current validation runs evaluate calibration on the same 30-document validation set used for early stopping (separate calibration fold / cross-validation needed for Phase 8–9 learned calibrators).
- **Remaining TrustDoc Core**: Evidence alignment & NLI/consistency verification, predictive uncertainty estimation, calibrated multi-signal reliability estimation (`ANSWER / REVIEW / ABSTAIN`), synthetic degradation robustness, `LoRA` efficiency profiling, and manuscript writing.
