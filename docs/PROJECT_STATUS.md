# TrustDoc — Project Status

**Last Updated:** 2027-01-01  
**Active Branch:** `main`  
**Overall Stage:** Phase 4 Complete (Document Quality & RapidOCR Baseline Cached; Phase 5 NLP & Layout-Aware Understanding Next)

## Verification Health

| Check | Command | Status | Scope |
|---|---|---|---|
| Unit Tests | `uv run pytest -v` | Passing (162/162) | `tests/unit/` (20 files) |
| Integration Tests | — | Not started | `tests/integration/` empty |
| Linter | `uv run ruff check .` | Passing | Full repo |
| Type Checker | `uv run mypy src` | Passing (0 errors) | 38 source files |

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

## Active Blockers & Gaps

- **Shared Validation/Calibration Split**: Current validation runs evaluate calibration on the same 30-document validation set used for MLP early stopping (separate calibration fold / cross-validation needed for learned calibrators).
- **Remaining TrustDoc Pipeline**: Pretrained NLP/layout models (`LayoutLMv3`), evidence retrieval, document QA, learned calibration, uncertainty estimation, evidence verification, and 3-way `ANSWER / REVIEW / ABSTAIN` decision logic are not yet implemented.
