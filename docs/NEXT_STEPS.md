# TrustDoc — Next Steps

Ordered queue of next actionable tasks. Work on one logically complete unit at a time.

## 1. Document Preprocessing & OCR Pipeline (Phase 4 / M5 — Priority: High)
- Evaluate lightweight, Apple-Silicon-compatible OCR options (e.g., `pytesseract` / Tesseract, `rapidocr-onnxruntime`, or macOS Vision / `easyocr` trade-offs) and add chosen dependency cleanly via `uv`.
- Implement `src/trustdoc/ocr/` to extract word tokens, bounding boxes, and OCR confidence scores from FUNSD images, plus image-quality metrics (blur/Laplacian variance, contrast, resolution).
- Compare OCR-extracted boxes/text against FUNSD ground-truth annotations to quantify baseline OCR noise before feeding into NLP/layout models.

## 2. NLP & Layout-Aware Document Understanding (Phase 5 / M5 — Priority: High)
- Add `transformers`, `datasets`, and `accelerate` (compatible with Apple Silicon CPU/MPS).
- Implement text-only (e.g., `bert-base-uncased` / `distilbert` or `MiniLM`), spatial-only, and layout-aware (`microsoft/layoutlmv3-base` or `layoutlm-base-uncased`) entity classification & key-value linking on FUNSD with 5-seed / multi-seed evaluation and `AURC` / `ECE` tracking.
- Quantify oracle-input vs OCR-input performance degradation (`H1`).

## 3. Evidence Retrieval, Document QA & Core Trustworthy Policy (Phase 6–9 / M6–M10 — Priority: Medium-High)
- Build region-level evidence retrieval + extractive/lightweight DocQA baseline (FUNSD QA/key-value + DocVQA subset + perturbed unanswerable queries inspired by `VRD-UQA`).
- Implement dedicated calibration folding, Temperature Scaling, uncertainty estimation, NLI/evidence-sufficiency verification, and the 3-way `ANSWER / REVIEW / ABSTAIN` reliability estimator under `src/trustdoc/core/`.
