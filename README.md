# TrustDoc — Trustworthy AI for Intelligent Document Understanding

**TrustDoc** is a reproducible M.Tech research and engineering project investigating **evidence-grounded, calibrated, and resource-efficient document intelligence** under local Apple Silicon compute constraints.

## Key Capabilities & Findings

- **OCR & Multimodal Layout Understanding**: Self-contained `RapidOCR` extraction (`95.07%` entity recall on FUNSD test) paired with sliding-window whole-document `DistilBERT` and `LayoutLMv3` (`0.7923` Oracle / `0.7335` RapidOCR held-out test Macro F1) + post-hoc Temperature Scaling.
- **Spatial-Hybrid Retrieval & Document QA**: BM25, TF-IDF, dense `MiniLM`, and 2D spatial-neighbor expansion (`0.4675` Oracle test `Recall@5`), evaluated across `RoBERTa-SQuAD2` and `LayoutLM-DocQA` (`651` validation / `898` held-out test queries with `35%` cross-document unanswerable items).
- **Calibrated Multi-Signal Selective Answering (`ANSWER / REVIEW / ABSTAIN`)**: Fuses predictive uncertainty, question/answer lexical grounding, spatial key-value alignment, cross-encoder NLI support (`nli-deberta-v3-small`), and OCR/image quality to cut QA reliability `ECE` by `>91%` (`0.3326 -> 0.0275` RapidOCR test; `0.3401 -> 0.0154` Oracle test), lift unanswerable `AUROC` (`0.7915 -> 0.9050` RapidOCR; `0.9864` Oracle), and keep `ANSWER`-bucket unanswerable leaks at `0.55%` (`1/182`) with `74.18%` valid precision.
- **Zero-Overhead Mergeable LoRA (`r=8`)**: Pure-PyTorch LoRA reduces trainable parameters to `0.23%–0.24%` (`<= 6e-6` merge diff) and cuts `DistilBERT` overconfidence (`ECE 0.1284 -> 0.0242`).
- **End-to-End Inference & CLI**: Unified `TrustDocPipeline` ([pipeline.py](file:///Users/bhanuprasadh/Desktop/KLU-M_Tech/1-2/DL-NLP/trustworthy_ai/src/trustdoc/pipeline.py)) and `trustdoc` CLI ([cli.py](file:///Users/bhanuprasadh/Desktop/KLU-M_Tech/1-2/DL-NLP/trustworthy_ai/src/trustdoc/cli.py)) with visual evidence overlays (`~1.6–2.6s` per query on Apple Silicon CPU).

## Quickstart & Full-Stack Application

### Backend API & Research Pipeline (`uv`)

```bash
uv sync
uv run mypy src
uv run ruff check .
uv run pytest -v

# Start FastAPI backend server (http://127.0.0.1:8000)
# Optional PostgreSQL: export TRUSTDOC_DATABASE_URL="postgresql+psycopg://user:pass@localhost:5432/trustdoc"
uv run trustdoc-api

# Or run CLI demo directly without starting the web app
uv run trustdoc --image data/raw/funsd/dataset/testing_data/images/83823750.png --question "What is the Sender Voice Number?"
```

### Frontend Workstation (`npm`)

```bash
cd frontend
npm install
npm run build
npm run dev   # Opens Vite UI at http://localhost:5173 proxied to /api -> :8000
```

## Repository Navigation

- **Manuscript & Thesis**: [manuscript.md](file:///Users/bhanuprasadh/Desktop/KLU-M_Tech/1-2/DL-NLP/trustworthy_ai/research/paper/manuscript.md) | [thesis.md](file:///Users/bhanuprasadh/Desktop/KLU-M_Tech/1-2/DL-NLP/trustworthy_ai/research/thesis/thesis.md)
- **Research Records**: [papers.csv](file:///Users/bhanuprasadh/Desktop/KLU-M_Tech/1-2/DL-NLP/trustworthy_ai/research/literature_review/papers.csv) | [gap_analysis.md](file:///Users/bhanuprasadh/Desktop/KLU-M_Tech/1-2/DL-NLP/trustworthy_ai/research/research_gap/gap_analysis.md) | [funsd_test_error_analysis.md](file:///Users/bhanuprasadh/Desktop/KLU-M_Tech/1-2/DL-NLP/trustworthy_ai/research/error_analysis/funsd_test_error_analysis.md)
- **Project Documentation**: [PROJECT_STATUS.md](file:///Users/bhanuprasadh/Desktop/KLU-M_Tech/1-2/DL-NLP/trustworthy_ai/docs/PROJECT_STATUS.md) | [ROADMAP.md](file:///Users/bhanuprasadh/Desktop/KLU-M_Tech/1-2/DL-NLP/trustworthy_ai/docs/ROADMAP.md) | [EXPERIMENT_LOG.md](file:///Users/bhanuprasadh/Desktop/KLU-M_Tech/1-2/DL-NLP/trustworthy_ai/docs/EXPERIMENT_LOG.md) | [ARCHITECTURE.md](file:///Users/bhanuprasadh/Desktop/KLU-M_Tech/1-2/DL-NLP/trustworthy_ai/docs/ARCHITECTURE.md)
