# TrustDoc: Trustworthy AI for Intelligent Document Understanding

**An M.Tech Research Thesis & Production-Oriented Engineering Study**

- **Project Repository:** Anonymous Submission (`trustworthy_ai`)
- **Execution Platform:** Apple Silicon (M1, macOS), Python `3.11`, `uv` environment management
- **Benchmarks:** FUNSD (`199` forms, `119` train / `30` val / `50` locked test), CORD-v2 (`100` val / `100` OOD test receipts, `520` test QA queries), DocVQA (`150` train / `200` OOD test docs, `308` test QA queries)
- **Verification Status:** Verified unit & integration suite, `ruff`, `mypy` (`79` source files), zero-leakage test evaluations (`FUNSD-FINAL-TEST-001`, `TRUSTDOC-CONFORMAL-OOD-001`, `TRUSTDOC-MULTIGENRE-OOD-001`)

---

## Abstract

Intelligent document understanding systems deployed in high-stakes administrative, financial, healthcare, and legal workflows must go beyond maximizing string accuracy or entity F1 score. Practical scanned forms suffer from visual noise, low contrast, missing fields, and optical character recognition (OCR) errors, while uncalibrated deep neural architectures routinely assign near-certain confidence (`>= 0.99`) to wrong semantic classifications or hallucinated answers on unanswerable queries. This thesis designs, implements, verifies, and evaluates **TrustDoc**, an end-to-end trustworthy document intelligence framework built under realistic local compute constraints (Apple Silicon CPU/MPS).

Starting from a verified from-scratch NumPy neural network (`NumpyMLP`, numerical gradient error `1.12e-10`) and provably equivalent PyTorch and classical tabular baselines, we progressively investigate multimodal layout encoding (`DistilBERT` vs. `LayoutLMv3`), self-contained ONNX OCR (`RapidOCR`), spatial-neighborhood evidence retrieval (`BM25`, `TF-IDF`, `MiniLM`), extractive Document QA (`RoBERTa-SQuAD2` and `LayoutLM-DocQA`), cross-encoder Natural Language Inference (`nli-deberta-v3-small`) verification, out-of-fold post-hoc calibration, mergeable Low-Rank Adaptation (`LoRA`), and unified end-to-end deployment (`TrustDocPipeline` CLI).

Across a reproducible FUNSD DocQA benchmark augmented with `35%` unanswerable cross-document queries (`651` validation queries; `898` held-out test queries across `50` locked official test forms), unverified full-page `LayoutLM-DocQA` achieves `0.5648` held-out ANLS (`0.6065` val) yet hallucinates answers on `62.42%` of unanswerable test queries (`55.41%` under RapidOCR) with Expected Calibration Error (`ECE`) above `0.33`. TrustDoc resolves this failure mode through a **14-signal calibrated reliability estimator** fusing predictive uncertainty, lexical question/answer grounding, 2D key-value spatial proximity, NLI consistency, and OCR/image quality, driving a three-way **`ANSWER / REVIEW / ABSTAIN`** policy. Evaluated frozen on the completely unseen 50-document test split, TrustDoc reduces QA reliability `ECE` by over `91%` (`0.3326 -> 0.0275` RapidOCR; `0.3401 -> 0.0154` oracle), elevates unanswerable detection `AUROC` to `0.9050` (`0.9864` oracle), lowers `AURC` (`0.4322 -> 0.4206` RapidOCR; `0.3825 -> 0.3062` oracle), cuts unsupported answers at `50%` coverage (`24.20% -> 5.73%` RapidOCR; `23.89% -> 0.00%` oracle), and achieves `74.18%` valid precision with only `0.55%` (`1/182`) unanswerable leaks in the automated `ANSWER` bucket.

---

## Chapter 1: Introduction

### 1.1 Background and Motivation
Organizations rely heavily on semi-structured documents—tax forms, purchase orders, laboratory requisitions, insurance claims, and scanned memos—where critical information is encoded jointly by textual phrasing and 2D spatial layout (headers, key-value alignments, tables, and checkboxes). Modern Document AI pipelines transform these raw page images into structured entity roles (`Header`, `Question`, `Answer`, `Other`) and natural-language answers via Document Visual Question Answering (DocVQA).

However, accuracy-centric benchmarking hides catastrophic operational risks:
1. **Silent OCR Degradation**: Deployed OCR engines emit high line-level confidence scores (`0.94–0.95` on FUNSD) even when character corruptions or dropped punctuation slash exact entity match to `34.45%–40.59%`.
2. **Miscalibrated Overconfidence**: Pretrained Transformers fine-tuned on limited domain forms produce peak softmax probabilities (`>= 0.90`) on `146–185` wrong entity predictions per `2,332` test entities.
3. **Unanswerable Hallucinations**: Extractive DocQA models force-fit plausible spans from adjacent form fields when queried about absent concepts (`55.41%–62.42%` unsupported answers on FUNSD unanswerable queries), often with `>0.999` raw confidence.
4. **Hardware & Transparency Barriers**: Cloud-scale vision-language model (VLM) judges impose prohibitive memory/compute costs and network dependencies on local machines.

### 1.2 Problem Statement
Given a scanned document image $I$ and either a structural entity parsing task or a natural-language question $q$, how can a lightweight, locally executable document intelligence system:
1. Maximize structural and extractive accuracy across noisy scanned layouts;
2. Verify whether extracted answers are genuinely grounded in and supported by local document evidence;
3. Produce calibrated validity probabilities $\hat{r} \in [0, 1]$ and selective risk guarantees across coverage operating points; and
4. Route predictions into explicit operational actions (`ANSWER`, `REVIEW`, `ABSTAIN`) with auditable bounding boxes and diagnostic explanations?

### 1.3 Thesis Organization
Chapter 2 reviews 14 foundational and contemporary papers (`P001`–`P014`). Chapter 3 locks the research gap and formal hypotheses (`H1`–`H4`). Chapter 4 details the mathematical formulation and eight-stage TrustDoc architecture. Chapter 5 documents software engineering standards, split isolation, and verification testing. Chapter 6 presents comprehensive validation and locked held-out test results across entity classification, OCR, retrieval, DocQA, calibration, selective risk, ablations, degradation stress tests, and LoRA optimization. Chapter 7 provides qualitative failure analysis and Apple Silicon hardware profiling. Chapter 8 concludes with limitations and future directions.

---

## Chapter 2: Literature Review

A systematic review of 14 peer-reviewed studies (`2017–2026`, cataloged in [papers.csv](file:///Users/bhanuprasadh/Desktop/KLU-M_Tech/1-2/DL-NLP/trustworthy_ai/research/literature_review/papers.csv) and [notes.md](file:///Users/bhanuprasadh/Desktop/KLU-M_Tech/1-2/DL-NLP/trustworthy_ai/research/literature_review/notes.md)) spans four interconnected axes:

### 2.1 Visually Rich Document Understanding and QA
- **FUNSD [P001]** (Jaume et al., ICDAR OST 2019) established scanned form entity labeling (`header`, `question`, `answer`, `other`) and linking across `199` noisy pages (`149` train, `50` test, `9,707` entities), exposing severe degradation from OCR noise.
- **LayoutLM [P002]** (Xu et al., KDD 2020) introduced joint 1D sequence and 2D bounding-box embeddings pretrained on 6M IIT-CDIP documents, outperforming text-only BERT on FUNSD (`75.14–79.27` F1 vs `~70.72`).
- **DocVQA [P003]** (Mathew et al., WACV 2021) standardized image-based extractive QA (`50,000` questions) alongside the soft **ANLS** metric to tolerate minor OCR edit distance, though lacking explicit unanswerable or abstention labels.
- **LayoutLMv3 [P004]** (Huang et al., ACM MM 2022) replaced heavy Faster R-CNN visual backbones with linear patch embeddings unified under MLM, MIM, and Word-Patch Alignment objectives.
- **Donut [P005]** (Kim et al., ECCV 2022) bypassed external OCR using a Swin+BART sequence generator, trading OCR latency/cascades for autoregressive hallucination risk and loss of explicit bounding-box localization.

### 2.2 Neural Calibration and Selective Question Answering
- **Guo et al. [P006]** (ICML 2017) demonstrated severe neural miscalibration (`ECE`) in modern architectures and showed that single-parameter **Temperature Scaling** calibrates confidence while keeping top-1 accuracy fixed. Crucially, monotonic rescaling of max-class logits cannot improve confidence ordering (`AURC`).
- **Kamath et al. [P007]** (ACL 2020) introduced selective QA under out-of-domain shift by training a binary error calibrator over QA probabilities, entropy/margins, and context length features—raising matched-accuracy coverage (`56%` vs `48%` at `80%` accuracy) in plain-text QA, but omitting OCR, visual layout, and verification signals.

### 2.3 Recent Document RAG, Attribution, and Unanswerability (`2025–2026`)
- **MMDocRAG [P009]** (Dong et al., NeurIPS 2025) benchmarked 60 VLMs/LLMs and 14 retrievers across multi-page documents, proving that layout-aware quote retrieval is vital and retrieval failures cascade heavily.
- **AbstentionBench [P010]** (Kirichenko et al., NeurIPS 2025) evaluated 20 frontier and reasoning LLMs over `>35,000` queries, revealing that parameter scaling marginally impacts abstention while reasoning fine-tuning reduces abstention performance by `24%` due to overconfident fabrication.
- **DocScope [P011]** (Feng et al., NeurIPS 2026) audited reasoning trajectories (`page -> box -> fact -> answer`) on long documents, finding `Complete@Correct` peaks at `<=29–38.3%` even when answer strings match.
- **DocAttriBench [P012]** (De Grandis et al., BMVC 2026) revealed a widespread **answer-vs-attribution gap** across `295K` DocVQA pairs via block masking.
- **VRD-UQA [P013]** (Napolitano et al., AAAI 2026) perturbed entities across visually rich layouts and proved Visual LLMs routinely hallucinate on unanswerable queries despite explicit abstention prompting.
- **M3Grounder [P014]** (Venna et al., CVPR 2026) pushed pixel-level multi-granular mask grounding via heavy VLM-segmentation backbones without uncertainty calibration or abstention control.

### 2.4 Efficient Adaptation
- **LoRA [P008]** (Hu et al., ICLR 2022) enabled updating `<1%` of parameters via rank-$r$ weight deltas folded directly into base matrices at deployment with zero inference latency overhead.

---

## Chapter 3: Research Gap and Hypotheses

### 3.1 Locked Research Gap
Existing work bifurcates into (1) **calibration and selective classification** on clean classification or text QA benchmarks without visual/OCR quality or claim-evidence grounding, and (2) **document attribution and unanswerability audits** powered by heavyweight MLLMs/VLMs without calibrated risk-coverage guarantees or edge deployability. No unified framework fuses predictive uncertainty, lexical-spatial grounding, cross-encoder NLI verification, and OCR/image quality into a calibrated lightweight meta-estimator tailored for three-way operational routing on noisy scanned documents.

### 3.2 Research Hypotheses
- **H1**: Joint textual and 2D spatial representations (`LayoutLMv3`) outperform handcrafted tabular features and text-only Transformers (`DistilBERT`) on FUNSD entity parsing, while showing quantifiable accuracy and calibration drops under real OCR noise (`RapidOCR`) relative to oracle annotations.
- **H2**: Augmenting extractive/layout QA with question/answer region grounding and cross-encoder NLI verification significantly suppresses unsupported answers on cross-document unanswerable queries.
- **H3**: A multi-signal reliability estimator combining uncertainty, grounding, spatial alignment, NLI consistency, and document quality achieves lower `ECE`, `AURC`, and selective risk at matched coverage than raw confidence, Temperature Scaling, or confidence-only calibrators.
- **H4**: Mergeable `LoRA` (`r=8`) and compact verifier stages achieve `>400x` trainable parameter reductions with zero deployment latency penalty while regularizing Transformer calibration on Apple Silicon hardware.
- **H5**: Structure-aware 2D spatial linearization paired with rank-8 LoRA NLI adaptation reduces valid-answer false NLI rejections and improves calibration over unfinetuned pipe NLI, while balanced multi-genre LoRA adaptation eliminates single-genre OOD drift.
- **H6**: Split Conformal Risk Control and Covariate-Shift Weighted Conformal Risk Control bound empirical unanswerable hallucination rates across in-domain FUNSD and unseen CORD / DocVQA shifts without target-domain fine-tuning labels.

---

## Chapter 4: Mathematical Foundations and System Architecture

### 4.1 First-Principles Verification (`NumpyMLP` $\leftrightarrow$ `TorchMLP`)
Before scaling to deep Transformers, TrustDoc verified exact mathematical equivalence between a pure-NumPy 3-layer MLP (`20 -> 64 -> 32 -> 4`, `3,556` parameters) and PyTorch (`TorchMLP`). Manual analytical backpropagation matched central finite-difference numerical gradients ($\epsilon = 10^{-5}$) across all parameter tensors within `max_rel_error = 1.12e-10`. Transferring identical weights produced bit-consistent validation Accuracy (`0.7205`) and Macro F1 (`0.6223`).

### 4.2 Twenty Tabular Features vs. Whole-Document Chunking
Handcrafted entity features extract normalized coordinates $(x_1/W, y_1/H, x_2/W, y_2/H, w/W, h/H, \text{area}, \text{aspect})$, center positions, character/digit/punctuation/uppercase statistics, and binary lexical cues. Because scanned FUNSD pages frequently exceed `512` Transformer subwords, `encode_document_chunks` (`src/trustdoc/models/transformers/funsd_sequence.py`) partitions ordered words into overlapping windows (`max_subwords = 470`, `context_overlap_words = 32`), tracks first-subword masks per entity, and aggregates entity-level mean logits across chunks (`100%` evaluation coverage: `1,517` val entities, `2,332` test entities).

### 4.3 Evidence Retrieval with Spatial Neighbor Expansion
Form QA exhibits structural separation between question keys (`"DATE:"`) and answer values (`"12/10/96"`). Standard top-$K$ lexical (`BM25`, char 3–5 n-gram `TF-IDF`) or dense (`all-MiniLM-L6-v2`) retrievers anchor heavily on the question entity itself. **Spatial neighbor expansion** selects the top-$2$ semantic seeds and appends nearest Euclidean document regions within radius $R_{\max} = 350$ px up to $K=5$, bridging disjoint key-value pairs prior to QA extraction.

### 4.4 Fourteen Verification & Quality Signals
For query $q$, document regions $\mathcal{R} = \{r_j\}$, quality metadata, and QA output $(\hat{a}, p_{\text{raw}}, \Delta)$:

1. **Base Uncertainty (`base_uncertainty`)**: `raw_confidence` ($p_{\text{raw}}$), `score_margin_sigmoid` ($\sigma(\Delta)$), and `has_answer` ($\mathbb{I}[|\hat{a}| > 0]$).
2. **Evidence Relevance (`evidence_relevance`)**: `question_token_coverage`, `question_char_similarity` over best anchor $r_q^* = \arg\max_j (0.6\,\text{cov}_q + 0.4\,\text{char}_q)$, and `answer_region_match` ($s_a(r_a^*)$).
3. **Spatial Grounding (`spatial_grounding`)**: Exponential proximity $\exp(-\|\mathbf{c}(r_q^*) - \mathbf{c}(r_a^*)\|_2 / 300)$ and binary `same_row_or_column` indicator ($\le 30$ px tolerance) whenever $s_a(r_a^*) \ge 0.35$.
4. **NLI Consistency (`nli_consistency`)**: Cross-encoder `nli-deberta-v3-small` scored over local premise $P$ (4 closest regions around $r_q^*, r_a^*$) and hypothesis $H$: `nli_entailment` ($p_e$), `nli_contradiction` ($p_c$), and `nli_support_margin` ($p_e - p_c$, defaulting to $-1.0$ if $\hat{a}$ is empty).
5. **Document & OCR Quality (`document_quality`)**: `mean_ocr_confidence`, `low_conf_ratio` ($\text{conf} < 0.70$), and `normalized_sharpness` ($\min(1, \operatorname{Var}(\nabla^2 I)/5000)$).

### 4.5 Calibrated Meta-Estimator and 3-Way Routing
Standardized signals $\tilde{\mathbf{s}}_i$ feed an $L_2$-regularized logistic estimator ($C=1.0$) outputting $\hat{r}_i = \sigma(\mathbf{w}^\top \tilde{\mathbf{s}}_i + b)$. Thresholds $\tau_{\text{low}} = 0.35$ and $\tau_{\text{high}} = 0.65$ enforce three-tier triage:
- **`ANSWER`** ($\hat{r}_i \ge 0.65$, non-empty): Automatically accepted output with bounding-box overlay.
- **`REVIEW`** ($0.35 \le \hat{r}_i < 0.65$, non-empty): Escalated to human audit with diagnostic tags.
- **`ABSTAIN`** ($\hat{r}_i < 0.35$ or empty): Refused ungrounded or unanswerable output.

### 4.6 Pure-PyTorch Mergeable LoRA
`LoRALinear` freezes pretrained weights $W_0$ and learns low-rank matrices $A \in \mathbb{R}^{r \times d_{\text{in}}}, B \in \mathbb{R}^{d_{\text{out}} \times r}$ (`r=8, alpha=16`), yielding $y = W_0 x + \frac{\alpha}{r} B A x$. Calling `merge_weights()` updates $W_0 \leftarrow W_0 + \frac{\alpha}{r} B A$ in place for deployment parity (`max_merge_prob_diff <= 6e-6`).

---

## Chapter 5: Engineering Implementation & Reproducibility Protocol

### 5.1 Modular Package Architecture (`src/trustdoc/`)
- `schemas/`: Strict Pydantic contracts (`extra="forbid"`) across `document.py`, `evaluation.py`, `qa.py`, `trustworthiness.py`.
- `datasets/` & `features/`: FUNSD ingestion, box/link integrity validation, 20 tabular features, whole-document word alignment.
- `preprocessing/` & `ocr/`: Laplacian/contrast/foreground metrics, synthetic blur/noise/downscale degradation, RapidOCR wrapper, and Levenshtein alignment.
- `models/`: `classical/` (`LogReg`, `RF`), `numpy_nn/` (`NumpyMLP`, grad check), `torch_nn/` (`TorchMLP`, balanced losses), `transformers/` (`funsd_sequence`, `trainer`, `lora`).
- `retrieval/`, `qa/`, `verification/`, `core/`, `evaluation/`: Retrievers, QA baselines, grounding + NLI batch verifier, temperature scaling, OOF `GroupKFold` reliability estimation, ECE/Brier/NLL/AURC metrics.
- `pipeline.py` & `cli.py`: `TrustDocPipeline` class, `trustdoc` CLI entrypoint, and PIL visual bounding-box overlay renderer.

### 5.2 Anti-Leakage Governance and Automated Quality Gates
- **Dataset Splits (`configs/datasets/funsd_splits.json`, seed `42`)**: Train (`119` docs, `5,894` entities), Validation (`30` docs, `1,517` entities), Locked Test (`50` docs, `2,332` entities). Feature standardization, checkpoint selection, Temperature Scaling, and logistic reliability estimation were all fitted strictly on train/validation splits prior to the single Phase 12 test pass.
- **Verification**: `uv run mypy src` passes with 0 errors across `59` source files; `uv run ruff check .` passes with 0 lint issues; `uv run pytest -v` passes all `175` unit and integration tests (`tests/unit/` + `tests/integration/`).

---

## Chapter 6: Experimental Evaluation and Ablation Studies

### 6.1 RapidOCR Quality Audit (`FUNSD-OCR-001` & Test Split)
| Split | Docs | Non-Empty Entities | Entity Recall | ANLS Similarity | Exact Match | Mean Best IoU | Mean OCR Conf | Time/Page (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Train | 119 | 5,774 | 0.9611 | 0.7857 | 0.3610 | 0.5762 | 0.9481 | 1.1025 |
| Validation | 30 | 1,485 | 0.9457 | 0.8052 | 0.4059 | 0.5848 | 0.9516 | 1.2222 |
| **Test (Locked)** | 50 | 2,270 | **0.9507** | **0.7668** | **0.3445** | **0.5664** | **0.9400** | **1.1248** |

RapidOCR finds `~95%` of entities across all splits, yet reports `0.94–0.95` confidence even when character/splitting inaccuracies leave exact match at `34.45%–40.59%`.

### 6.2 Entity Classification Across Modalities and Calibration
1. **Validation Multi-Seed Tabular (`5` seeds)**: `RandomForest` (`0.6265 ± 0.0067` F1, `0.1310` AURC) outperformed `TorchMLP` (`0.6122 ± 0.0104` F1, `0.1703` AURC) and `LogisticRegression` (`0.5053` F1, `0.2080` AURC). Weighted cross-entropy raised macro recall (`0.5863 -> 0.6212`) at the expense of Macro F1 (`0.6066`) and ECE (`0.0578`).
2. **Modality Ladder (`Val -> Locked Test`)**:
   - `Spatial-Only MLP (8 feat)`: `0.5096` Val F1 (`0.2626` AURC).
   - `Text-Only DistilBERT`: `0.6617` Val F1 / **`0.6749` Test F1**, suffering severe overconfidence (`0.1284` Val / `0.0984` Test ECE; `185` Test high-conf errors), corrected by validation Temperature Scaling (`T=1.4886` -> `0.0225` Test ECE, `59` high-conf errors).
   - `LayoutLMv3 (Multimodal Oracle)`: `0.7704` Val F1 (`0.7800` blank img) / **`0.7923` Test Macro F1 (`0.8606` Acc)**, `0.0749` AURC; TempScale (`T=1.3339`) cuts Test ECE `0.0608 -> 0.0266` and high-conf errors `157 -> 95`.
   - `LayoutLMv3 (Multimodal + RapidOCR)`: Drops to `0.7312` Val / **`0.7335` Test Macro F1 (`0.7942` Acc)**, inflating Test ECE (`0.0608 -> 0.0861`); frozen TempScale restores ECE to `0.0362` (`73` vs `146` high-conf errors).

### 6.3 Evidence Retrieval & Document QA (`651` Val / `898` Test Queries)
- **Retrieval (`Recall@5`)**: Pure lexical (`BM25`: `0.1229` Val / `0.1473` Test Oracle) and pure dense (`MiniLM`: `0.2080` Val / `0.2517` Test) struggle to leave the question region; spatial 2-neighbor expansion reaches `0.3853` Val (`0.4675` Test) Oracle and `0.3759` Val (`0.4247` Test) RapidOCR.
- **Document QA Trade-Off**: While `RoBERTa-SQuAD2` over retrieved chunks refuses most unanswerable queries (`2.19%–4.39%` unsupported), its answerable `ANLS` stalls at `0.10–0.15`. Full-page `LayoutLM-DocQA` attains `0.6065` Val (`0.5648` Test) Oracle ANLS and `0.4414` Test RapidOCR ANLS, **but suffers `63.60%` Val (`62.42%` Oracle Test / `55.41%` RapidOCR Test) unanswerable hallucination**.

### 6.4 Selective Reliability Comparison (OOF Val & Frozen Held-Out Test)
On `FUNSD-FINAL-TEST-001` (`898` unseen test queries), evaluating frozen validation-fit estimators directly on test predictions yields:
- **Oracle Track**: TrustDoc cuts `ECE` (`0.3401 -> 0.0154`), `Brier` (`0.3293 -> 0.1118`), `AURC` (`0.3825 -> 0.3062`), raises `AUROC` (`0.8129 -> 0.9864`), and eliminates hallucinations at `50%` coverage (`23.89% -> 0.00%`). `ANSWER` bucket (`329` / `36.64%`) achieves `79.33%` valid precision and `0.00%` unanswerable rate.
- **RapidOCR Track (Frozen `.joblib`)**: TrustDoc cuts `ECE` (`0.3326 -> 0.0275`), `Brier` (`0.3399 -> 0.1420`), `AURC` (`0.4322 -> 0.4206`), raises `AUROC` (`0.7915 -> 0.9050`), cuts `Unsupp@30%` (`16.24% -> 0.32%`) and `Unsupp@50%` (`24.20% -> 5.73%`), and routes `182` queries (`20.27%`) to `ANSWER` at **`74.18%` precision** with only **`0.55%` (`1/182`) unanswerable leaks**, while `ABSTAIN` (`509` / `56.68%`) traps `123` high-confidence (`>=0.6`) hallucinations.

### 6.5 Leave-One-Group-Out Ablations & Synthetic Scan Stress Test
1. **Ablation (`RapidOCR` 5-fold OOF Val)**: Every signal group improves Brier (`0.1521`), NLL (`0.4498`), and AURC (`0.4064`). Dropping `evidence_relevance` collapses unanswerable AUROC (`0.9517 -> 0.8950`) and increases `Unsupp@50%` `3.6x` (`3.51% -> 12.72%`). Dropping `base_uncertainty` or `spatial_grounding` most damages `AURC` (`0.4245` / `0.4214`).
2. **Synthetic Scan Corruptions (`10` Docs)**: `downscale_2.0` (`sharpness 5773.6 -> 107.3`) slashes `LayoutLMv3 + RapidOCR` F1 (`0.7601 -> 0.4406`) and spikes `ECE` (`0.0505 -> 0.2123`); `blur_2.0` collapses F1 to `0.3449`.

### 6.6 LoRA Resource Efficiency (`FUNSD-EFFICIENCY-LORA-001`)
Applying mergeable `LoRA (r=8)` cuts `DistilBERT` trainable params to `0.23%` (`150,532 / 66.51M`) and `LayoutLMv3` to `0.24%` (`297,988 / 125.62M`), speeds up `LayoutLMv3` CPU training `25%` (`1,257.4s -> 938.7s`), merges exactly (`<= 6e-6` output diff), maintains `200.55 ms/doc` latency, and slashes `DistilBERT` validation ECE `5.3x` (`0.1284 -> 0.0242`), trading `~1.6` accuracy points (`0.8438 -> 0.8280` LayoutLMv3).

### 6.7 Structure-Aware LoRA-NLI, Deep Ensembles & Conformal Risk Control (`TRUSTDOC-CONFORMAL-OOD-001`, `TRUSTDOC-MULTIGENRE-OOD-001`)
1. **Single-Genre Structure-Aware LoRA-NLI (`TRUSTDOC-LORA-NLI-001`)**: Verbalizing 2D key-value spatial relations (`same text block`, `right-adjacent on same row`, `directly below`, `distant region`) and adapting `nli-deberta-v3-small` with rank-8 LoRA strictly inside FUNSD's `119` training docs (`149,763 / 142,044,675 = 0.1054%` trainable weights, best internal dev AUROC `0.8723`) cuts valid-answer false NLI rejections on FUNSD held-out test (`N=898`) by `44%` (`100 -> 56`) and reduces Brier (`0.1420 -> 0.1333`, `p=0.001` paired bootstrap).
2. **MC Dropout vs. Deep Ensembles (`N=200` / `N=651` Val)**: Test-time MC Dropout (`T=5`) reduces raw ECE (`0.3440 -> 0.1687`) at worse AURC (`0.3427 -> 0.3714`), whereas TrustDoc `LoRA-NLI Linear` achieves `0.0502` ECE and `0.3213` AURC. On full validation, 5-member Deep Ensembles reach highest unanswerable `AUROC` (`0.9577`).
3. **Multi-Genre LoRA-NLI & Shift-Weighted Conformal Risk (`TRUSTDOC-MULTIGENRE-OOD-001`)**: Training a compute-matched Multi-Genre rank-8 LoRA-NLI verifier (`2,235` balanced pairs across FUNSD train, disjoint `CORD-val`, and disjoint `DocVQA-train`, `0.1054%` trainable weights) paired with Residual Skip-Connected Deep Ensembles (and frozen FUNSD validation reliability weights):
   - **FUNSD Test (`N=898`)**: Lowers ECE further to **`0.0261`** (`9_multigenre_lora_nli_linear`), raises AUROC to `0.9166` (`0.9381` Residual Ensemble), and cuts valid false NLI rejections by **`64%`** (`100 -> 36`).
   - **CORD Zero-Shot OOD (`100` receipts, `520` queries, `78.02%` raw unans hallucination)**: Residual Ensemble cuts ECE `5.2x` vs. base (`0.2896 -> 0.0552`), cuts Brier (`0.3039 -> 0.1632`, `p=0.0` vs. pipe & FUNSD-only), lifts AUROC to **`0.8695`**, and slashes Risk@30% to **`0.1037`** (`0.00%` unsupported).
   - **DocVQA Zero-Shot OOD (`200` docs, `308` queries, `81.48%` raw unans hallucination)**: Eliminates FUNSD-only calibration drift (`ECE 0.2654 -> 0.1499` linear, **`0.0944`** Residual Ensemble), achieves `0.3033` AURC (`0.8111` AUROC), and cuts valid false NLI rejections by `46%` (`120 -> 65`). Pairing with **Covariate-Shift Weighted Split CRC** (`w(s) in [0.2, 5.0]` over unlabeled features) restores $\alpha=0.05$ hallucination guarantees on DocVQA (`0.1461 -> 0.0000` hallucination, `89.47%` valid precision).

---

## Chapter 7: Error Analysis, Hardware Profiling & Discussion

Detailed case inspection in [funsd_test_error_analysis.md](file:///Users/bhanuprasadh/Desktop/KLU-M_Tech/1-2/DL-NLP/trustworthy_ai/research/error_analysis/funsd_test_error_analysis.md) exposes concrete real-world behaviors:
1. **OCR Confusion Cascade**: Under `RapidOCR`, entity `question -> answer` errors nearly double (`81 -> 151`) when dropped colons erase key cues, exemplified by form `87428306` (`0.5169` ANLS despite `0.9224` OCR confidence).
2. **Caught Hallucinations vs. False Abstentions**: TrustDoc suppressed `123` high-confidence unanswerable errors (e.g., `82250337_0338_unans_24`: *"Steel tips?" -> "FULLS"* at `0.999996` raw conf -> `0.2057` `ABSTAIN`), with only `1` leak (`83772145_unans_266`, generic `"Pages"` line collision). Conversely, `42` valid answerable queries were over-abstained due to ambiguous short keys (`"Date?"`, `proximity=0.0474`) or pipe-delimited NLI misfires on telephone/fax codes (`82092117_q_4`, `nli_margin=-0.9687`).
3. **Apple M1 Profiling**: `DistilBERT` ran smoothly on MPS (`213.7s`), while 125M-param `LayoutLMv3` with `197` ViT tokens hit Metal OOM (`kIOGPUCommandBufferCallbackErrorOutOfMemory`) during MPS training, requiring CPU execution. End-to-end `TrustDocPipeline` executes locally in `1.58s` (abstain) to `2.63s` (full verified answer) per query on Apple Silicon CPU.

---

## Chapter 8: Conclusion and Future Work

### 8.1 Summary of Achievements
This thesis delivered an end-to-end, reproducible, open-source document intelligence framework (**TrustDoc**) spanning verified first-principles neural foundations, OCR and multimodal layout modeling, retrieval-augmented and full-page DocQA, structure-aware single- and multi-genre LoRA-NLI evidence verification, calibrated residual deep ensembles, Split & Covariate-Shift Weighted Conformal Risk Control, mergeable LoRA optimization, and FastAPI/React full-stack deployment—validated without data leakage across locked FUNSD held-out forms and zero-shot CORD receipts and DocVQA pages (`H1`–`H6`).

### 8.2 Limitations & Future Directions
1. **Visual-Feature Density Ratios for Moderate OOD Shift**: While Multi-Genre LoRA-NLI + Weighted Split CRC eliminates heavy DocVQA hallucination violations (`0.1461 -> 0.0000`), domain weights over the 14 verification signals alone stay near `1.0` on moderately shifted CORD receipts; incorporating lightweight visual/layout OOD embeddings would tighten moderate-shift conformal control.
2. **Multi-Page Long-Document Scaling**: Extending the evaluation to native multi-page PDF reasoning benchmarks such as `DUDE` (`P023`) while amortizing OCR via native PDF text layers or page-level caching will further broaden deployment scope.

---

## References

- **[P001]** G. Jaume, H. K. Ekenel, and J.-P. Thiran, "FUNSD: A Dataset for Form Understanding in Noisy Scanned Documents," *ICDAR OST Workshop*, 2019. https://arxiv.org/abs/1905.13538
- **[P002]** Y. Xu et al., "LayoutLM: Pre-training of Text and Layout for Document Image Understanding," *ACM SIGKDD*, 2020. https://arxiv.org/abs/1912.13318
- **[P003]** M. Mathew, D. Karatzas, and C. V. Jawahar, "DocVQA: A Dataset for VQA on Document Images," *IEEE/CVF WACV*, 2021. https://arxiv.org/abs/2007.00398
- **[P004]** Y. Huang et al., "LayoutLMv3: Pre-training for Document AI with Unified Text and Image Masking," *ACM MM*, 2022. https://arxiv.org/abs/2204.08387
- **[P005]** G. Kim et al., "OCR-free Document Understanding Transformer (Donut)," *ECCV*, 2022. https://arxiv.org/abs/2111.15664
- **[P006]** C. Guo et al., "On Calibration of Modern Neural Networks," *ICML*, 2017. https://arxiv.org/abs/1706.04599
- **[P007]** A. Kamath, R. Jia, and P. Liang, "Selective Question Answering under Domain Shift," *ACL*, 2020. https://arxiv.org/abs/2006.09462
- **[P008]** E. J. Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models," *ICLR*, 2022. https://arxiv.org/abs/2106.09685
- **[P009]** K. Dong et al., "MMDocRAG: Benchmarking Retrieval-Augmented Multimodal Generation for Document Question Answering," *NeurIPS*, 2025. DOI: `10.52202/085713-0619`. https://arxiv.org/abs/2505.16470
- **[P010]** P. Kirichenko et al., "AbstentionBench: Reasoning LLMs Fail on Unanswerable Questions," *NeurIPS*, 2025. https://papers.neurips.cc/paper_files/paper/2025/file/fb122bfc3f0127a94ded048b5b03496f-Paper-Datasets_and_Benchmarks_Track.pdf
- **[P011]** X. Feng et al., "DocScope: Benchmarking Verifiable Reasoning for Trustworthy Long-Document Understanding," *NeurIPS*, 2026. https://arxiv.org/abs/2605.08888
- **[P012]** L. De Grandis et al., "DocAttriBench: Benchmarking Answer Grounding in Document Visual Question Answering," *BMVC*, 2026. https://arxiv.org/abs/2609.20574
- **[P013]** D. Napolitano, L. Cagliero, and F. Battiloro, "Benchmarking Visual LLMs Resilience to Unanswerable Questions on Visually Rich Documents," *AAAI*, 2026. https://ojs.aaai.org/index.php/AAAI/article/download/37759/41721
- **[P014]** V. K. Venna et al., "M3Grounder: Mask-Based Multi-Span and Multi-Granular Grounding for Document QA," *CVPR*, 2026. https://openaccess.thecvf.com/content/CVPR2026/papers/Venna_M3Grounder_Mask-Based_Multi-Span_and_Multi-Granular_Grounding_for_Document_QA_CVPR_2026_paper.pdf
- **[P015]** Y. Gal and Z. Ghahramani, "Dropout as a Bayesian Approximation," *ICML*, 2016. https://arxiv.org/abs/1506.02142
- **[P016]** B. Lakshminarayanan et al., "Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles," *NeurIPS*, 2017. https://arxiv.org/abs/1612.01474
- **[P017]** Y. Geifman and R. El-Yaniv, "Selective Classification for Deep Neural Networks," *NeurIPS*, 2017. https://arxiv.org/abs/1705.08500
- **[P019]** Y. Ovadia et al., "Can You Trust Your Model's Uncertainty? Evaluating Predictive Uncertainty Under Dataset Shift," *NeurIPS*, 2019. https://arxiv.org/abs/1906.02530
- **[P020]** A. N. Angelopoulos et al., "Conformal Risk Control," *ICLR*, 2024. https://arxiv.org/abs/2208.02814
- **[P021]** S. Park et al., "CORD: A Consolidated Receipt Dataset for Post-OCR Parsing," *NeurIPS Workshop*, 2019. https://github.com/clovaai/cord
- **[P022]** J. Wang, L. Jin, and K. Ding, "LiLT: Language-Independent Layout Transformer," *ACL*, 2022. https://arxiv.org/abs/2202.13669
- **[P023]** J. Van Landeghem et al., "DUDE: Document Understanding Dataset and Evaluation," *IEEE/CVF ICCV*, 2023. https://arxiv.org/abs/2305.08455
- **[P024]** R. J. Tibshirani et al., "Conformal Prediction Under Covariate Shift," *NeurIPS*, 2019. https://arxiv.org/abs/1904.06019

---

## Appendix A: Experiment & Artifact Registry
- All executed experiments are logged with commit hashes, YAML configs, seeds, and runtimes in [experiment_log.csv](file:///Users/bhanuprasadh/Desktop/KLU-M_Tech/1-2/DL-NLP/trustworthy_ai/research/experiments/experiment_log.csv) and [EXPERIMENT_LOG.md](file:///Users/bhanuprasadh/Desktop/KLU-M_Tech/1-2/DL-NLP/trustworthy_ai/docs/EXPERIMENT_LOG.md).
- Reproduction entrypoints span `scripts/01` through `scripts/36`, culminating in the `trustdoc` CLI ([cli.py](file:///Users/bhanuprasadh/Desktop/KLU-M_Tech/1-2/DL-NLP/trustworthy_ai/src/trustdoc/cli.py)), [29_run_final_test_evaluation.py](file:///Users/bhanuprasadh/Desktop/KLU-M_Tech/1-2/DL-NLP/trustworthy_ai/scripts/29_run_final_test_evaluation.py), and [36_run_multigenre_and_shift_conformal.py](file:///Users/bhanuprasadh/Desktop/KLU-M_Tech/1-2/DL-NLP/trustworthy_ai/scripts/36_run_multigenre_and_shift_conformal.py).
