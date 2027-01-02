# TrustDoc — Trustworthy AI for Intelligent Document Understanding

**TrustDoc** is a reproducible M.Tech research and engineering project investigating **evidence-grounded, calibrated, and resource-efficient document intelligence** under local Apple Silicon compute constraints.

## Key Capabilities & Findings

- **OCR & Multimodal Layout Understanding**: Self-contained `RapidOCR` extraction (`95.07%` entity recall on FUNSD test) + sub-second native PDF text extraction (`pypdfium2`), paired with sliding-window whole-document `DistilBERT` and `LayoutLMv3` (`0.7923` Oracle / `0.7335` RapidOCR held-out test Macro F1) + post-hoc Temperature Scaling.
- **Spatial-Hybrid Retrieval & Document QA**: BM25, TF-IDF, dense `MiniLM`, and 2D spatial-neighbor expansion (`0.4675` Oracle test `Recall@5`), evaluated across `RoBERTa-SQuAD2` and `LayoutLM-DocQA` (`651` validation / `898` held-out test FUNSD queries, plus zero-shot OOD benchmarks on `CORD-v2` `520` receipt queries and `DocVQA` `308` queries).
- **Multi-Genre LoRA-NLI, Residual Ensembles & Shift-Weighted Conformal Risk Control (`ANSWER / REVIEW / ABSTAIN`)**: Structure-aware 2D spatial linearization + compute-matched rank-8 LoRA-NLI verifier (`0.1054%` trainable params across FUNSD/CORD/DocVQA) cuts FUNSD RapidOCR reliability `ECE` to `0.0261`, lowers valid-answer false NLI rejections by `64%` (`100 -> 36`), slashes zero-shot `CORD` OOD `ECE` (`0.2896 -> 0.0552`) and `DocVQA` OOD `ECE` (`0.3211 -> 0.0944`), and uses Covariate-Shift Weighted Split Conformal Risk Control to enforce `<= 0.0032` hallucination bounds under heavy distribution shift (`89.5%–91.7%` valid precision).
- **Hybrid RAG + Evidence-Grounded Generative QA (`Qwen/Qwen2.5-0.5B-Instruct`)**: BM25 + `all-MiniLM-L6-v2` dense fallback + 2D spatial-neighbor region expansion paired with local `GroundedQwenGenerator` synthesis, multi-turn pronoun follow-up resolution, multi-page PDF cross-page Q&A search, and NLI + calibrated reliability verification (`ANSWER / REVIEW / ABSTAIN`), plus optional local Ollama Metal acceleration via `TRUSTDOC_OLLAMA_MODEL`.
- **Full-Stack Document Intelligence Application**: FastAPI + SQLAlchemy (SQLite / PostgreSQL) + React/TypeScript/Vite workstation featuring automatic multi-page PDF search, natural grounded summaries and analytical QA, an interactive **Visual Page & Highlighted Boxes | Extracted Text & Fields** inspector, conversation management, and a live Research Laboratory dashboard (`192` unit/integration tests passing).

## Quickstart & Full-Stack Application

### Backend API & Research Pipeline (`uv`)

```bash
uv sync
uv run mypy src
uv run ruff check .
uv run pytest -v

# Start FastAPI backend server (http://127.0.0.1:8000)
# Optional stronger local GPU generation via Ollama: export TRUSTDOC_OLLAMA_MODEL="qwen2.5:3b"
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
