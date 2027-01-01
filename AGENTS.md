# AGENTS.md — Permanent TrustDoc Agent Instructions

## Project Identity

- **Project**: TrustDoc — Trustworthy AI for Intelligent Document Understanding (M.Tech Research & Engineering).
- **Environment**: macOS Apple Silicon, Python 3.11 managed with `uv`.

## Session Startup Protocol

At the start of every session:

1. Read `AGENTS.md`, `docs/PROJECT_STATUS.md`, `docs/ROADMAP.md`, and `docs/NEXT_STEPS.md`.
2. Check `git status` and recent `git log --oneline -n 5`.
3. Review the latest entries in `docs/EXPERIMENT_LOG.md` and `research/experiments/experiment_log.csv`.
4. Identify completed, in-progress, and blocked tasks before writing code.
5. Work on one logically complete unit of work at a time, then verify, document, and commit.

## Engineering Standards

- Use `uv run` for all Python, `pytest`, `ruff`, and `mypy` invocations.
- Mandatory checks before committing code changes:
  - `uv run pytest -v`
  - `uv run ruff check .`
  - `uv run mypy src`
- Keep reusable library logic inside `src/trustdoc/`; keep `scripts/` thin orchestration wrappers over `src/trustdoc/`.
- Store experiment parameters under `configs/` (never hardcode hyperparameters solely in scripts).
- Never introduce heavy or paid cloud dependencies without explicit user approval. Account for Apple Silicon memory/compute constraints when selecting models.

## Research Integrity & Data Hygiene

- **Test Split Isolation**: The official FUNSD held-out test set (`50` documents in `configs/datasets/funsd_splits.json`) MUST remain untouched until final benchmark evaluation.
- **No Data Leakage**: Fit all scalers, encoders, and calibrators strictly on training (or dedicated calibration) folds.
- **No Fabrication**: Never fabricate citations, DOIs, experimental numbers, or claim a run succeeded without executing and observing its outputs.
- **Log Everything**: Register all executed experiments in `research/experiments/experiment_log.csv` and summarize findings (including negative results and limitations) in `docs/EXPERIMENT_LOG.md`.

## Maintained Project Documents

- `AGENTS.md` — Permanent agent instructions (this file).
- `docs/PROJECT_STATUS.md` — Current repository health, metrics, and blockers.
- `docs/ROADMAP.md` — Unified milestones and checklist.
- `docs/ARCHITECTURE.md` — Current and target system architecture.
- `docs/EXPERIMENT_LOG.md` — Narrative comparison of executed experiments.
- `docs/RESEARCH_DECISIONS.md` — Architectural and experimental decisions with rationale.
- `docs/NEXT_STEPS.md` — Immediate prioritized action queue.
