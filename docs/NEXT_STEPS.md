# TrustDoc — Next Steps

All planned research, engineering, multi-dataset OOD, conformal risk control, and publication manuscript deliverables (`M1`–`M13`, Phases `0`–`15`) are complete and verified.

## Optional Submission & Deployment Extensions
1. **Compile Double-Blind PDF Manuscript**: Upload [manuscript.tex](file:///Users/bhanuprasadh/Desktop/KLU-M_Tech/1-2/DL-NLP/trustworthy_ai/research/paper/manuscript.tex), [references.bib](file:///Users/bhanuprasadh/Desktop/KLU-M_Tech/1-2/DL-NLP/trustworthy_ai/research/paper/references.bib), and [figures](file:///Users/bhanuprasadh/Desktop/KLU-M_Tech/1-2/DL-NLP/trustworthy_ai/research/paper/figures) to Overleaf (or install TeX Live / Tectonic locally) to render the camera-ready PDF for ACL Findings, EMNLP, or ICDAR submission.
2. **Multi-Genre NLI Training Extension**: Extend FUNSD LoRA-NLI adaptation with open-genre narrative/tabular pairs (e.g., DocVQA training split) to reduce cross-genre ECE drift on non-form documents.
3. **Interactive Web Application Runtime**: Restart `uv run trustdoc-api` to load the updated `trustdoc_reliability_rapidocr_v2.joblib` and `artifacts/models/lora_nli_verifier` checkpoints into the FastAPI inference service.
