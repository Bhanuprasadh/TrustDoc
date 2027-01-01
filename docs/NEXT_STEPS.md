# TrustDoc — Next Steps

Ordered queue of next actionable tasks. Work on one logically complete unit at a time.

## 1. Resource-Efficient Optimization & Apple Silicon Profiling (`Phase 10 / M11` — Priority: High)
- Benchmark `LoRA` / parameter-efficient adaptation (`peft` or lightweight custom LoRA layers) and compact encoder/QA configurations vs full `LayoutLMv3` on Apple M1 memory, model size, and inference latency (`H4`).
- Measure end-to-end TrustDoc pipeline latency breakdown (OCR + LayoutLM-DocQA + Grounding + NLI + Reliability Estimator).

## 2. Integrated End-to-End TrustDoc Pipeline, Demo & Integration Tests (`Phase 11 / M12` — Priority: High)
- Build `src/trustdoc/pipeline.py` (clean end-to-end single-document inference returning `TrustDecisionRecord` with extracted answer, evidence boxes, reliability score, `ANSWER / REVIEW / ABSTAIN`, and diagnostic reasons).
- Add CLI demo / FastAPI or lightweight local web demo + end-to-end `tests/integration/` suite.

## 3. Final Held-Out Test Evaluation, Error Analysis & Manuscript (`Phase 12–14 / M13` — Priority: High)
- Lock all hyperparameters and run the **one-time final benchmark evaluation on the 50 held-out FUNSD test documents** (entity classification, retrieval, QA, verification, and selective answering).
- Document qualitative error analysis (`research/error_analysis/`) and complete `research/paper/manuscript.md` & `research/thesis/thesis.md`.
