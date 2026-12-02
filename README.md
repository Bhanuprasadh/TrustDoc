# TrustDoc — Trustworthy AI for Intelligent Document Understanding

## Overview

TrustDoc is an M.Tech research and engineering project investigating trustworthy, evidence-grounded and resource-efficient document understanding.

## Research Focus

- Multimodal document understanding.
- Evidence retrieval and alignment.
- Answer verification.
- Uncertainty calibration.
- Selective answering.
- Resource-efficient artificial intelligence.

## Proposed Architecture

Document Input → Preprocessing → OCR → Multimodal Representation → Evidence Retrieval → Question Answering → Verification → Uncertainty Estimation → Decision.

## Technology Stack

Python, NumPy, Pandas, Scikit-learn, PyTorch, OpenCV, Hugging Face Transformers, FAISS, FastAPI and React.

Additional dependencies will be introduced incrementally.

## Environment Setup

Requirements: Python 3.11, uv and Git.

```bash
uv sync
uv run pytest -v
uv run ruff check .
```

## Research Documentation

- RESEARCH.md — Research objectives.
- ROADMAP.md — Development milestones.
- research/ — Literature review, hypotheses and experiments.
- docs/ — Architecture and technical documentation.

## Project Status

Research and development in progress.

## Research Integrity

All reported experimental results must be reproducible and supported by actual execution. Proposed research contributions remain provisional until validated.