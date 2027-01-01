# TrustDoc — System Architecture

## 1. Currently Implemented Architecture (Phase 3 Baseline)

The current codebase implements a modular tabular/neural entity classification pipeline on FUNSD oracle inputs:

```text
FUNSD Raw JSON + PNG (data/raw/funsd/dataset)
  │
  ├──▶ trustdoc.datasets.funsd (FUNSDDataset)
  ├──▶ trustdoc.datasets.validation (validate_document, is_valid_box)
  │
  ▼
trustdoc.features.entity_features (extract_entity_features: 20 spatial + lexical features)
  │
  ▼
Train-Only StandardScaler ──▶ data/processed/funsd/{train,validation}_scaled.npz
  │
  ├──▶ trustdoc.models.classical (LogisticRegression, RandomForestClassifier)
  ├──▶ trustdoc.models.numpy_nn (NumpyMLP, SGD, numerical gradient_check)
  └──▶ trustdoc.models.torch_nn (TorchMLP, balanced_class_weights, NumPy transfer)
         │
         ▼
Validation Evaluation & Post-Hoc Reliability Scripts (scripts/15, 16, 21)
  ──▶ artifacts/experiments/<EXPERIMENT_ID>/ (metrics, predictions, calibration, risk-coverage)
```

### Package Layout (`src/trustdoc/`)

- `datasets/`: Dataset loading and structural integrity validation.
- `features/`: Handcrafted 20-dimensional entity feature extraction.
- `models/classical/`: Scikit-learn baseline wrappers.
- `models/numpy_nn/`: Pure NumPy MLP, activations, losses, initializers, SGD, gradient check, trainer.
- `models/torch_nn/`: PyTorch MLP, parameter conversion to/from NumPy, class-weighted loss helpers, trainer.
- `core/`, `schemas/`: Reserved placeholders for unified decision policies, reliability estimators, and Pydantic data contracts.

## 2. Target End-to-End TrustDoc Architecture (Research Vision)

```text
Document Input (Image / PDF)
  │
  ▼
[1. Preprocessing & Quality Assessment] ──▶ Quality Signals (blur, resolution, OCR confidence)
  │
  ▼
[2. OCR & Layout Extraction] ──▶ Words, Entities, Bounding Boxes, Reading Order
  │
  ▼
[3. Multimodal Document Representation] ──▶ Text + Spatial Layout + Visual Embeddings
  │
  ├──▶ [4. Evidence Retrieval & Indexing] ──▶ Top-K Candidate Evidence Regions
  │
  ▼
[5. Document Question Answering] ──▶ Candidate Answer + Attention/Grounding Spans
  │
  ▼
[6. Evidence Verification] ──▶ Relevance, Sufficiency & Answer-Evidence Consistency
  │
  ▼
[7. Calibrated Reliability & Uncertainty Estimator] ──▶ Calibrated Risk Score
  │
  ▼
[8. Selective Decision Policy]
  ├──▶ ANSWER  (high confidence + sufficient verified evidence)
  ├──▶ REVIEW  (moderate uncertainty / partial or conflicting evidence)
  └──▶ ABSTAIN (high risk / insufficient evidence / OOD or degraded input)
```
