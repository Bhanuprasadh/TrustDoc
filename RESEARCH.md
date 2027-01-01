# Trustworthy AI for Intelligent Document Understanding

## Research Title

Evidence-Aware Selective Answering for Resource-Efficient and Trustworthy Multimodal Document Understanding.

*Working title — subject to literature review.*

## Problem Statement

Document understanding systems can produce incorrect or unsupported answers when processing complex, noisy, ambiguous or incomplete documents.

This research investigates whether evidence verification, multimodal document representation and calibrated uncertainty can improve the reliability of document question-answering systems.

## Research Objectives

1. Develop a document understanding pipeline incorporating textual, visual and spatial information.
2. Establish reproducible document understanding and question-answering baselines.
3. Retrieve and align answers with supporting document evidence.
4. Investigate claim-level evidence verification.
5. Develop calibrated uncertainty estimation and selective answering mechanisms.
6. Evaluate computational efficiency and resource consumption.

## Research Questions

- RQ1: Does multimodal representation improve document understanding compared with text-only approaches?
- RQ2: Does evidence verification reduce unsupported answers?
- RQ3: Can selective answering reduce prediction risk while maintaining useful coverage?
- RQ4: What trade-offs exist between computational efficiency and reliability?
- RQ5: How robust is the proposed system across different document layouts and quality levels?

## Proposed Methodology

Document ingestion → Preprocessing → OCR → Multimodal representation → Evidence retrieval → Question answering → Evidence verification → Uncertainty estimation → Selective answering.

## Decision Mechanism

- ANSWER: Sufficient supporting evidence and acceptable estimated risk.
- REVIEW: Uncertain, ambiguous or conflicting evidence.
- ABSTAIN: Insufficient evidence or unacceptable estimated risk.

## Evaluation Metrics

- Classification: Accuracy, Precision, Recall, F1-score.
- Question answering: Exact Match, ANLS.
- Retrieval: Recall@K, Precision@K, MRR.
- Evidence grounding: Evidence Precision, Recall, IoU.
- Trustworthiness: Unsupported Answer Rate, ECE, Brier Score, Selective Risk, Coverage.
- Efficiency: Latency, Throughput, Peak Memory, Model Size.

## Research Integrity

All experiments must be reproducible. Results must be obtained through actual execution. Research novelty must be supported by a systematic literature review.

## Current Status

See [docs/PROJECT_STATUS.md](docs/PROJECT_STATUS.md) and [docs/EXPERIMENT_LOG.md](docs/EXPERIMENT_LOG.md) for live repository status and baseline results.

- Development environment and modular `src/trustdoc/` package initialized (`uv`, `pytest`, `ruff`, `mypy`).
- FUNSD dataset validated (SHA256 verified, 119/30/50 document-level split, 20 standardized features).
- Oracle entity classification baselines executed (`FUNSD-LOGREG-001`, `FUNSD-RF-001`, `FUNSD-NUMPY-MLP-001`, `FUNSD-TORCH-MLP-001`, `FUNSD-TORCH-MLP-WEIGHTED-001`).
- Literature review (`P001`–`P014` in `research/literature_review/papers.csv` and `notes.md`) completed; research gap locked (`RD-0005`).
- OCR, NLP/layout-aware models, document QA, evidence verification, and core trustworthiness methods next.