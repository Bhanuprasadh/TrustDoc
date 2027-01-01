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
