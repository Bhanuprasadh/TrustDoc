# TrustDoc — System Architecture

## 1. End-to-End Implemented Architecture

TrustDoc executes an eight-stage modular document understanding, evidence verification, and calibrated selective-answering pipeline:

```text
Document Input (Image PNG + Query)
  │
  ▼
[1. Preprocessing & Quality] ──▶ trustdoc.preprocessing (laplacian sharpness, contrast, degradation)
  │
  ▼
[2. OCR & Region Ordering]  ──▶ trustdoc.ocr.RapidOCRExtractor (lines, polygons, confidences)
  │
  ▼
[3. Multimodal Encoders]    ──▶ trustdoc.models.{classical, numpy_nn, torch_nn, transformers (+ lora)}
  │
  ├──▶ [4. Spatial Retrieval] ─▶ trustdoc.retrieval (BM25, TF-IDF, MiniLM + 2-neighbor expansion)
  │
  ▼
[5. Document QA Baselines]  ──▶ trustdoc.qa (RoBERTa-SQuAD2, LayoutLM-DocQA -> answer, conf, margin)
  │
  ▼
[6. Evidence Verification]  ──▶ trustdoc.verification (anchor/answer grounding, proximity, nli-deberta-v3-small)
  │
  ▼
[7. Reliability Calibration]──▶ trustdoc.core (TemperatureScaler, MultiSignalReliabilityEstimator, GroupKFold)
  │
  ▼
[8. Three-Way Selective Policy] (TrustDocPipeline + CLI + PIL Evidence Overlay)
  ├──▶ ANSWER  (r >= 0.65 & non-empty answer)
  ├──▶ REVIEW  (0.35 <= r < 0.65 & non-empty answer)
  └──▶ ABSTAIN (r < 0.35 or empty output)
```

## 2. Package Layout (`src/trustdoc/`)

- `schemas/`: Strict Pydantic contracts (`document.py`, `evaluation.py`, `qa.py`, `trustworthiness.py`).
- `datasets/` & `features/`: FUNSD loader, integrity validator, word-level entity alignment (`funsd_entities.py`), and 20 tabular entity features (`entity_features.py`).
- `preprocessing/` & `ocr/`: Image sharpness/contrast metrics, synthetic corruptions, ONNX RapidOCR extraction, reading-order sorting, and Levenshtein alignment.
- `models/`: Pure NumPy MLP (`numpy_nn/`), PyTorch MLP with NumPy weight transfer (`torch_nn/`), scikit-learn baselines (`classical/`), and sliding-window Transformers + mergeable `LoRALinear` (`transformers/`).
- `retrieval/` & `qa/`: Document region indexing (`BM25`, `TF-IDF`, `MiniLM`, spatial neighbors), FUNSD answerable+unanswerable QA dataset builder, ANLS/EM/F1 metrics, and QA inference wrappers.
- `verification/` & `core/`: Question/answer region matching, spatial alignment, batch NLI verification (`extract_verification_signals_batch`), temperature scaling, OOF `GroupKFold` reliability estimation, and 3-way policy logic.
- `evaluation/`: Classification, calibration (`ECE`, `Brier`, `NLL`), selective risk (`AURC`, `Risk@Cov`), confusion/reliability plotting, and multi-seed aggregation.
- `pipeline.py` & `cli.py`: Production-oriented `TrustDocPipeline` inference orchestration, visual overlay renderer, and `trustdoc` CLI entrypoint.
- `db/` (`models.py`, `session.py`): SQLAlchemy 2.0 ORM supporting local SQLite by default and PostgreSQL via `TRUSTDOC_DATABASE_URL`.
- `services/` (`inference.py`, `documents.py`, `evaluations.py`): Decoupled application service layer keeping PDF rendering, background OCR, model inference, and artifact analytics strictly separate from API routing.
- `api/` (`app.py`, `routes.py`): FastAPI REST server (`trustdoc-api`) exposing `/api/health`, `/api/documents`, `/api/documents/upload`, `/api/documents/{id}/pages/{p}`, `/api/documents/{id}/qa`, and `/api/experiments/overview`.
- `frontend/`: Standalone React + TypeScript + Vite + Tailwind CSS + shadcn/ui workstation (`DocumentSidebar`, `DocumentCanvas` with interactive bounding-box overlays, `TrustInspector` 14-signal breakdown, and Recharts `EvaluationDashboard`).
