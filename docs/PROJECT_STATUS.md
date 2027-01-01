# TrustDoc — Project Status

**Last Updated:** 2027-01-01  
**Active Branch:** `main`  
**Overall Stage:** Phase 3 / Milestone M1–M3 Cleanup Complete (Oracle Tabular Entity Classification Baselines Done; Literature Review & NLP/Layout/QA/Trustworthiness Core Pending)

## Verification Health

| Check | Command | Status | Scope |
|---|---|---|---|
| Unit Tests | `uv run pytest -v` | Passing (146/146) | `tests/unit/` (17 files) |
| Integration Tests | — | Not started | `tests/integration/` empty |
| Linter | `uv run ruff check .` | Passing | Full repo |
| Type Checker | `uv run mypy src` | Passing (0 errors) | 24 source files |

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
6. Post-hoc validation reliability analysis (10-bin ECE, multiclass Brier, confidence-threshold risk-coverage) via `scripts/16_analyze_reliability.py`.

## Active Blockers & Gaps

- **Literature Review Pending**: All 14 candidate papers in `research/literature_review/papers.csv` are marked `Pending review`; research novelty claim remains unverified.
- **Evaluation Duplication**: Classification, calibration, and selective-prediction logic is duplicated across scripts instead of living in a shared `src/trustdoc/` module.
- **Single-Seed & Shared Validation Split**: All 5 runs use seed `42` only and evaluate calibration on the same 30-document validation set used for early stopping.
- **Core TrustDoc Pipeline Unbuilt**: OCR, pretrained NLP/layout models, evidence retrieval, document QA, learned calibration, uncertainty estimation, evidence verification, and 3-way `ANSWER / REVIEW / ABSTAIN` decision logic are not yet implemented.
