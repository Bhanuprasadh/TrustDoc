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
