# TrustDoc: Multi-Signal Evidence Verification and Calibrated Selective Answering for Resource-Constrained Document Intelligence

**Author:** TrustDoc Research Project (M.Tech Dissertation Study)  
**Repository:** [Bhanuprasadh/TrustDoc](https://github.com/Bhanuprasadh/TrustDoc)  
**Target Venues:** Document Intelligence / Trustworthy NLP Tracks (ICDAR, ACL Findings, EMNLP, or NeurIPS Datasets & Benchmarks)

---

## Abstract

Pretrained multimodal Transformers have substantially improved structural form parsing and document visual question answering (DocVQA), yet practical deployment on noisy scanned documents remains undermined by overconfident hallucinations, ungrounded answers on unanswerable queries, and silent optical character recognition (OCR) failure cascades. On the FUNSD form understanding benchmark, we show that even a layout-aware DocQA model (`LayoutLM-DocQA`) achieving `0.6065` validation (`0.5648` test) ANLS on answerable queries simultaneously hallucinates spurious answers on `63.60%` validation (`62.42%` oracle test; `55.41%` RapidOCR test) of unanswerable cross-document queries, with severe miscalibration (`ECE = 0.3188–0.3673`). Existing remedies typically rely either on post-hoc temperature scaling, which leaves selective ranking (`AURC`) invariant, or on cloud-scale vision-language judges. We propose **TrustDoc**, a lightweight, Apple-Silicon-executable framework that couples compact document understanding backbones with a calibrated **multi-signal reliability estimator** fusing five interpretable signal families: base predictive uncertainty, lexical-region question/answer grounding, 2D spatial proximity and key-value alignment, cross-encoder NLI evidence consistency (`nli-deberta-v3-small`), and image/OCR quality indicators. This estimator drives a three-way operational decision policy (`ANSWER`, `REVIEW`, `ABSTAIN`). Across strict zero-leakage validation (`N=651` queries) and a locked one-time held-out evaluation on all `50` official FUNSD test documents (`2,332` entities, `898` QA queries), TrustDoc reduces reliability `ECE` by over `91%` (`0.3326 -> 0.0275` RapidOCR; `0.3401 -> 0.0154` oracle), elevates unanswerable detection `AUROC` to `0.9050` (`0.9864` oracle), lowers `AURC` (`0.4322 -> 0.4206` RapidOCR; `0.3825 -> 0.3062` oracle), and cuts the unsupported answer rate at `50%` coverage from `24.20%` to `5.73%` (`23.89% -> 0.00%` oracle), restricting unanswerable leaks in the automated `ANSWER` tier to `0.55%` (`1/182`) while achieving `74.18%` valid answer precision.

---

## 1. Introduction

Automated understanding of scanned administrative forms, invoices, and regulatory filings requires integrating noisy optical character recognition (OCR), 2D geometric layout comprehension, semantic role labeling, and evidence-grounded question answering (QA). Despite rapid progress from layout-aware pretrained encoders such as LayoutLM [P002] and LayoutLMv3 [P004] to OCR-free generative Transformers [P005] and multimodal large language models (MLLMs), high aggregate accuracy frequently masks severe reliability failures when systems encounter missing fields, blurred scans, or layout-perturbed queries.

Recent empirical audits highlight two structural failure modes in document AI. First, modern neural networks remain systematically overconfident under distribution shifts and real-world noise [P006, P007]. Second, scaling model size or applying reasoning fine-tuning does not confer reliable abstention: Frontier models in AbstentionBench [P010] and Visual LLMs in VRD-UQA [P013] frequently fabricate plausible-sounding answers to unanswerable document queries even under explicit abstention prompts, while DocScope [P011] and DocAttriBench [P012] reveal that correct final answers often rest on ungrounded or broken reasoning chains (`Complete@Correct <= 38.3%`). Moreover, parameter-heavy VLM/segmentation pipelines [P014] exceed memory and latency budgets on edge hardware such as Apple Silicon laptops, where users require auditable predictions rather than opaque black-box generations.

We address these challenges in **TrustDoc**, an end-to-end trustworthy document intelligence system engineered and benchmarked from first principles under local compute constraints (Apple Silicon M1 CPU/MPS). Rather than trusting raw softmax confidence or deploying a multi-billion-parameter generative judge, TrustDoc introduces a **5-group, 14-feature multi-signal reliability estimator** that audits candidate extractions and drives a 3-way selective policy (`ANSWER`, `REVIEW`, `ABSTAIN`). Concretely, our work makes four contributions:

1. **Controlled Modality, OCR Degradation & Hardware Profiling on FUNSD**: Using exact sliding-window whole-document chunking without entity truncation (`119` train / `30` validation / `50` locked test docs), we quantify the jump from handcrafted tabular features (`0.6450` test Macro F1) and text-only `DistilBERT` (`0.6749` F1) to multimodal `LayoutLMv3` (`0.7923` oracle F1, `0.7335` RapidOCR F1), while exposing severe OCR confidence overconfidence (`0.9400` mean OCR confidence vs. `34.45%` exact entity match on test) and MPS memory limits (`H1`, `H4`).
2. **Spatial-Neighborhood Retrieval & Verification-Aware Form QA**: We construct a reproducible `651`-query validation and `898`-query held-out test FUNSD DocQA benchmark combining genuine `question -> answer` pairs (`65%`) with cross-document unanswerable queries (`35%`). We show that spatial-neighbor expansion nearly doubles/triples retrieval `Recall@5` (`0.1473–0.2517 -> 0.4315–0.4675` oracle test), while exposing an accuracy-vs-hallucination paradox in full-page `LayoutLM-DocQA` (`0.5648` ANLS alongside a `62.42%` unanswerable hallucination rate).
3. **Calibrated Multi-Signal Reliability Estimation & 3-Way Selective Policy**: Combining predictive uncertainty, question/answer region grounding, spatial key-value proximity/alignment, cross-encoder NLI support (`nli-deberta-v3-small`), and image/OCR quality yields `ECE <= 0.0275`, cuts `AURC` and unsupported answers at matched coverage (`H2`, `H3`), and transfers cleanly from validation (`GroupKFold`) to the unseen 50-document test split.
4. **Zero-Overhead LoRA Adaptation & End-to-End Diagnostic Pipeline**: A pure-PyTorch LoRA implementation (`r=8`) cuts trainable parameters to `0.23%–0.24%`, merges with `<= 6e-6` output drift, reduces `DistilBERT` overconfidence (`ECE 0.1284 -> 0.0242`), and powers a complete CLI/API pipeline (`~1.6–2.6 s/query` on Apple Silicon CPU) with visual bounding-box overlays and traceable abstention tags.

---

## 2. Related Work

### 2.1 Visually Rich Document Understanding and Document QA
Jaume et al. [P001] introduced **FUNSD** (`199` scanned forms across `149` training and `50` test documents) to benchmark noisy form parsing, demonstrating that heterogeneous spatial layouts defeat plain OCR pipelines. **LayoutLM** [P002] bridged text and 2D bounding-box embeddings (`1D + 2D` spatial positions), raising FUNSD entity F1 substantially over text-only BERT, while **LayoutLMv3** [P004] unified text tokens and linear visual patch embeddings via Masked Language Modeling, Masked Image Modeling, and Word-Patch Alignment without brittle CNN region detectors. Mathew et al. [P003] formulated **DocVQA** and proposed Average Normalized Levenshtein Similarity (**ANLS**) to tolerate minor OCR character noise. To remove OCR latency and error cascades entirely, Kim et al. [P005] introduced **Donut** (Swin + BART), though OCR-free autoregressive decoders remain vulnerable to hallucinations and lose explicit token bounding-box grounding.

### 2.2 Calibration, Selective Prediction, and Abstention
Guo et al. [P006] established that deep networks suffer severe overconfidence as measured by **Expected Calibration Error (ECE)** and demonstrated that single-parameter **Temperature Scaling** calibrates probabilities without modifying argmax accuracy. However, because temperature scaling is strictly monotonic on confidence rankings, it cannot lower the **Area Under the Risk-Coverage Curve (AURC)** when a model ranks incorrect or unanswerable outputs above correct ones. Kamath et al. [P007] addressed selective QA under domain shift by training an auxiliary binary error predictor using softmax probabilities, margins, and input statistics, improving accuracy-coverage trade-offs over raw probabilities—yet only in plain-text QA without layout, OCR, or claim-verification features.

Recent 2025–2026 benchmarks underscore that unanswerability and faithfulness remain unsolved even in frontier models. **AbstentionBench** [P010] evaluated 20 frontier and reasoning LLMs across 35,000+ queries, finding that scaling barely improves abstention and reasoning fine-tuning can degrade abstention by `24%` on average. **VRD-UQA** [P013] perturbed visually rich multi-page documents and observed that Visual LLMs routinely hallucinate answers to unanswerable queries despite explicit prompting. **MMDocRAG** [P009] demonstrated the necessity of layout-aware multimodal retrieval before generation, while **DocScope** [P011] (`Complete@Correct <= 38.3%`), **DocAttriBench** [P012], and **M3Grounder** [P014] proved a wide gap between answer string accuracy and element-level evidence localization.

---

## 3. Problem Formulation

1. **Research Problem**: How can deep learning document intelligence systems integrate text, 2D spatial layout, and visual cues with uncertainty estimation, confidence calibration, and evidence verification to remain accurate and detect ungrounded, unanswerable, or OCR-degraded predictions under local compute constraints?
2. **Motivation**: Standard form parsers and DocVQA encoders emit high raw softmax probabilities (`>= 0.90–0.99`) even on misclassified entities, broken OCR tokens, and absent cross-document fields.
3. **Existing Limitations**: Text-only models ignore spatial form keys; OCR-only pipelines fail silently (`0.94` OCR confidence vs `34.45%` exact match); post-hoc temperature scaling does not fix selective ranking (`AURC`); and frontier VLM attribution pipelines omit calibrated abstention or exceed Apple Silicon memory budgets.
4. **Research Questions (`RQ1`–`RQ6`)**: How effectively do multimodal Transformers model text/layout/vision (`RQ1`), how do calibration & uncertainty stabilize entity classification (`RQ2`), how can NLI + spatial grounding quantify evidence sufficiency (`RQ3`), can selective answering lower risk at matched coverage (`RQ4`), how do models behave under OCR and scan noise (`RQ5`), and how do retrieval + QA integrate to catch unsupported claims (`RQ6`)?
5. **Scope, Candidate Methodologies & Objectives**: Beginning with verified NumPy/PyTorch baselines and random forests, we progress to sliding-window `DistilBERT`, multimodal `LayoutLMv3`, spatial-hybrid retrieval (`BM25`/`TF-IDF`/`MiniLM`), extractive/layout DocQA (`RoBERTa-SQuAD2`, `LayoutLM-DocQA`), cross-encoder NLI (`nli-deberta-v3-small`), and mergeable `LoRA`, evaluated under `ECE`, `Brier`, `NLL`, `AURC`, `ANLS`, `EM`, `AUROC`, and Unsupported Answer Rate.

---

## 4. Research Gap

Literature synthesis across `P001`–`P014` reveals a clear bifurcation:
- **Calibration & selective QA works** [P006, P007] optimize probabilistic reliability on generic classification or plain-text SQuAD-style shifts, ignoring OCR noise, image blur/contrast degradation, 2D spatial key-value alignment, and element-level evidence verification.
- **Document grounding & VRD unanswerability studies** [P009, P011, P012, P013, P014] diagnose hallucination and weak attribution using heavyweight VLM judges or segmentation decoders unsuitable for calibrated risk-coverage deployment on resource-constrained devices.

TrustDoc fills this gap by formulating selective document QA as **calibrated multi-signal verification** using lightweight components, producing well-calibrated reliability probabilities ($\hat{r} \in [0, 1]$), selective risk guarantees across coverage levels, and deterministic three-tier routing (`ANSWER`, `REVIEW`, `ABSTAIN`) with human-readable diagnostic reasons.

---

## 5. Proposed Method and System Architecture

We test four concrete research hypotheses:
- **H1 (Multimodal Representation & OCR Sensitivity)**: Integrating text and 2D layout significantly improves entity classification and DocQA over handcrafted tabular features and text-only models on FUNSD, while exposing measurable calibration and risk degradation under real OCR versus oracle annotations.
- **H2 (Evidence Verification Suppresses Hallucinations)**: Cross-encoder NLI verification paired with question/answer region grounding detects cross-document unanswerable queries and lowers unsupported answer rates relative to unverified DocQA models.
- **H3 (Multi-Signal Selective Answering Dominates Single-Signal Baselines)**: Fusing uncertainty, evidence relevance, spatial alignment, NLI support, and document quality yields lower `ECE`, `AURC`, and selective risk at matched coverage than raw confidence, Temperature Scaling, or confidence-only calibrators.
- **H4 (Parameter-Efficient Adaptation on Edge Hardware)**: Pure-PyTorch mergeable LoRA (`r=8`) reduces trainable parameters by `>400x` with zero merged inference latency overhead and acts as an implicit regularizer against overconfidence.

### 5.1 Zero-Leakage Document-Level Split Discipline
To avoid overfitting the `50`-document official FUNSD test split (`2,332` entities), we deterministically partitioned the `149` FUNSD training documents (`seed=42`) into `119` training (`5,894` entities) and `30` validation (`1,517` entities) documents. All neural weights, Z-score feature scalers, post-hoc temperature parameters $T$, and logistic reliability estimators $\theta$ were trained or fitted **strictly** on the train/validation partitions before executing a single locked test evaluation. On validation reliability experiments (`TRUSTDOC-VERIFICATION-SELECTIVE-001`), out-of-fold estimation used **5-fold `GroupKFold` grouped by `document_id`** so no document's layout or vocabulary ever crossed train/calibration fold boundaries.

### 5.2 Eight-Stage Inference Architecture

The unified inference engine ([TrustDocPipeline](file:///Users/bhanuprasadh/Desktop/KLU-M_Tech/1-2/DL-NLP/trustworthy_ai/src/trustdoc/pipeline.py)) executes eight modular stages per document query:

```text
Document Page (PNG/Image) + User Query q
  │
  ▼
[1. Image Quality & RapidOCR] ──▶ Lines, Polygons, Mean/Low-Conf Ratio, Laplacian Sharpness
  │
  ▼
[2. Reading-Order Region Construction] ──▶ Normalized 2D DocumentRegions (oracle or OCR)
  │
  ├──▶ [3. Spatial-Hybrid Retrieval] (BM25 / TF-IDF / Dense MiniLM + 2-Neighbor Expansion)
  │
  ▼
[4. Document QA Extractor] (LayoutLM-DocQA / RoBERTa-SQuAD2) ──▶ Answer â, p_raw, Score Margin Δ
  │
  ▼
[5. Lexical & Spatial Evidence Grounding] ──▶ Anchor Region r_q, Answer Region r_a, Prox, Alignment
  │
  ▼
[6. NLI Claim-Evidence Verifier] (nli-deberta-v3-small) ──▶ Entailment p_e, Contradiction p_c
  │
  ▼
[7. Multi-Signal Reliability Estimator] (14 Signals -> Standardized Logistic Score r̂ ∈ [0,1])
  │
  ▼
[8. Three-Way Selective Decision Policy]
  ├── r̂ >= τ_high (0.65) & |â|>0  ──▶ ANSWER  (Auto-accept + bounding-box overlay)
  ├── τ_low <= r̂ < τ_high & |â|>0 ──▶ REVIEW  (Human verification queue + signal tags)
  └── r̂ < τ_low (0.35) or |â|=0   ──▶ ABSTAIN (Refuse ungrounded / unanswerable claim)
```

---

## 6. Mathematical Formulation

### 6.1 Post-Hoc Temperature Scaling
Given pre-softmax logits $\mathbf{z}_i \in \mathbb{R}^K$ and ground-truth class $y_i \in \{1, \dots, K\}$ on a held-out calibration fold, Temperature Scaling [P006] optimizes a single scalar $T > 0$ via negative log-likelihood (NLL) minimization:

$$\hat{p}_i = \operatorname{softmax}\!\left(\frac{\mathbf{z}_i}{T}\right), \qquad T^* = \arg\min_{T \in [0.05, 10]} \left( -\frac{1}{N}\sum_{i=1}^N \log \hat{p}_{i, y_i} \right)$$

For binary QA confidence $c_i \in (0, 1)$, we convert to log-odds logits $\mathbf{z}_i = [\log(1 - c_i), \log c_i]$ before optimizing $T^*$ against binary answer correctness $y_i^{\text{QA}} = \mathbb{I}[\text{answerable}(x_i) \land \text{ANLS}(\hat{a}_i, \mathcal{A}_i) \ge 0.5]$.

### 6.2 Grounding, Spatial Proximity, and NLI Verification Signals
For query string $q$, document regions $\mathcal{R} = \{r_j\}_{j=1}^M$, and candidate answer span $\hat{a}$:

1. **Question Anchor Grounding**: Let $T(s)$ denote alphanumeric tokens and $\operatorname{sim}_{\text{lev}}$ normalized Levenshtein similarity. Each region receives token coverage $\operatorname{cov}_q(r_j) = |T(q) \cap T(r_j)| / \max(|T(q)|, 1)$ and character similarity $\operatorname{char}_q(r_j) = \operatorname{sim}_{\text{lev}}(q, r_j)$. The anchor region maximizes weighted relevance:
   $$r_q^* = \arg\max_{r_j \in \mathcal{R}} \left[ 0.6 \cdot \operatorname{cov}_q(r_j) + 0.4 \cdot \operatorname{char}_q(r_j) \right]$$
2. **Answer Region Match & Directional Spatial Proximity**: Let $s_a(r_j) \in [0, 1]$ measure exact/substring/Levenshtein match between normalized $\hat{a}$ and region $r_j$, yielding answer region $r_a^* = \arg\max_{r_j} s_a(r_j)$. Provided $s_a(r_a^*) \ge 0.35$, let $\mathbf{c}(r)$ denote bounding-box center $(c_x, c_y)$. We compute exponential distance decay and rectilinear key-value alignment ($\delta = 30$ px):
   $$\operatorname{prox}(r_q^*, r_a^*) = \exp\!\left(-\frac{\|\mathbf{c}(r_q^*) - \mathbf{c}(r_a^*)\|_2}{300}\right), \qquad \operatorname{aligned} = \mathbb{I}\!\left[|c_y(r_q^*) - c_y(r_a^*)| \le \delta \lor |c_x(r_q^*) - c_x(r_a^*)| \le \delta \lor |x_1(r_q^*) - x_1(r_a^*)| \le \delta\right]$$
3. **NLI Evidence Support Margin**: Selecting up to four spatially closest regions around $(r_q^*, r_a^*)$ as premise $P$ and formatting declarative claim $H = \text{"According to the document, the answer to } q \text{ is } \hat{a}\text{"}$, `cross-encoder/nli-deberta-v3-small` outputs probabilities $(p_{\text{ent}}, p_{\text{con}})$ and signed margin $m_{\text{NLI}} = p_{\text{ent}} - p_{\text{con}}$.
4. **Document & OCR Quality**: RapidOCR line statistics yield mean line confidence $\bar{c}_{\text{OCR}}$, low-confidence fraction ($\text{conf} < 0.70$), and normalized grayscale Laplacian sharpness $\min(1, \operatorname{Var}(\nabla^2 I) / 5000)$.

### 6.3 Multi-Signal Reliability Estimator & 3-Way Decision Policy
Collecting all 14 signals into vector $\mathbf{s}_i \in \mathbb{R}^{14}$ (with standardized training mean $\boldsymbol{\mu}$ and scale $\boldsymbol{\sigma}$), TrustDoc estimates calibrated validity probability via $L_2$-regularized logistic regression ($C=1.0$):

$$\hat{r}_i = \mathbb{P}\!\left(y_i^{\text{QA}} = 1 \mid \mathbf{s}_i\right) = \sigma\!\left(\mathbf{w}^\top \left(\frac{\mathbf{s}_i - \boldsymbol{\mu}}{\boldsymbol{\sigma}}\right) + b\right)$$

The operational decision rule maps non-empty answers to $\{\text{ANSWER}, \text{REVIEW}, \text{ABSTAIN}\}$ using pre-specified thresholds $\tau_{\text{low}} = 0.35$ and $\tau_{\text{high}} = 0.65$:

$$\pi(\hat{r}_i, \hat{a}_i) = \begin{cases} \text{ABSTAIN} & \text{if } |\operatorname{strip}(\hat{a}_i)| = 0 \text{ or } \hat{r}_i < \tau_{\text{low}} \\ \text{REVIEW} & \text{if } \tau_{\text{low}} \le \hat{r}_i < \tau_{\text{high}} \\ \text{ANSWER} & \text{if } \hat{r}_i \ge \tau_{\text{high}} \end{cases}$$

### 6.4 Evaluation Metrics & Mergeable Low-Rank Adaptation (LoRA)
We evaluate calibration using 10-bin **ECE**, **Brier Score**, and **NLL**, and selective prediction using **AURC** (area under cumulative selective risk $R(c) = \frac{1}{|S_c|}\sum_{i \in S_c} \mathbb{I}[y_i = 0]$ as coverage $c$ spans $(0, 1]$), **Risk@Cov**, **Unsupported Answer Rate** (fraction of unanswerable queries receiving a non-empty response above threshold), and **Answerable Detection AUROC**.

For parameter-efficient adaptation [P008], each frozen projection $W_0 \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ receives a rank-$r$ update ($r=8$, $\alpha=16$): $W' = W_0 + \frac{\alpha}{r} B A$, where $A \sim \mathcal{U}_{\text{Kaiming}}$ and $B = \mathbf{0}$. At deployment, $B A$ is folded directly into $W_0$ (`merge_weights`), eliminating adapter runtime overhead.

---

## 7. Experimental Setup

- **Dataset & QA Benchmark**: Official FUNSD [P001] (`199` scanned forms: `119` train / `30` val / `50` locked test). For Document QA, all non-trivial linked `question -> answer` pairs form positive queries (`423` val, `584` test), augmented with `35%` cross-document unanswerable swaps (`228` val, `314` test) verified to exclude target documents containing matching question keys (`651` total val queries, `898` total test queries).
- **OCR Engine**: Self-contained ONNX PP-OCR (`rapidocr-onnxruntime==1.4.4`, `1.10–1.22 s/page` on Apple Silicon CPU).
- **Backbones**:
  - Tabular baselines (`20` geometric + lexical features): `LogisticRegression`, `RandomForestClassifier` (`100` trees), and `NumpyMLP` / `TorchMLP` (`20-64-32-4`, verified numerically equivalent via gradient check max rel error `1.12e-10`).
  - Entity sequence encoders (`max_subwords=470`, `overlap=32` sliding window with entity-level logit pooling): `distilbert-base-uncased` (`66.37M`) and `microsoft/layoutlmv3-base` (`125.33M`, CPU `batch_size=4` because `197` ViT patch tokens trigger M1 MPS out-of-memory).
  - Retrievers & QA: `BM25`, char n-gram `TF-IDF`, `sentence-transformers/all-MiniLM-L6-v2` + spatial 2-neighbor expansion; `deepset/roberta-base-squad2` and `impira/layoutlm-document-qa`.
  - Verifier: `cross-encoder/nli-deberta-v3-small`.
- **Reproducibility & Baselines**: All experiments track git hashes and YAML configs in `configs/experiments/` and pass `175` unit/integration tests, `ruff`, and `mypy`. Selective QA compares: (1) Base QA confidence, (2) Validation-fit Temperature Scaling, (3) Confidence Calibrator Only (`Kamath et al.` [P007] feature subset), (4) Verification Signals Only, and (5) **TrustDoc Multi-Signal** (`14` signals).

---

## 8. Results

### 8.1 OCR Overconfidence & Entity Classification Across Modalities (Validation & Held-Out Test)

On `RapidOCR`, entity detection recall is strong (`94.57%` validation; `95.07%` test across `2,270` entities), yet character-level distortion keeps normalized exact entity match at only `40.59%` validation (`34.45%` test) and ANLS at `0.8052` (`0.7668` test), **even while RapidOCR reports `0.9516` (`0.9400` test) mean confidence**.

Table 1 summarizes entity classification across modalities on both validation (`N=1,517`) and the unseen locked test split (`N=2,332`).

| Model / Modality | Val Acc | Val Macro F1 | Test Acc | Test Macro F1 | Test ECE (Raw → Scaled) | Test High-Conf Err (`>=0.9`, Raw → Scaled) | Test AURC |
|---|---:|---:|---:|---:|---:|---:|---:|
| `TorchMLP` (`8` spatial only, seed 42) | 0.6249 | 0.5096 | — | — | — | — | — |
| `LogisticRegression` (`20` features) | 0.6823 | 0.5053 | 0.6810 | 0.5524 | 0.0309 | 42 | 0.1963 |
| `TorchMLP` (`20-64-32-4` feat) | 0.7205 | 0.6223 | 0.7200 | 0.6308 | 0.0355 → 0.0349 | 27 → 27 | 0.1438 |
| `RandomForest` (`20` features, `100` trees) | 0.7363 | 0.6260 | 0.7513 | 0.6450 | 0.0280 | 25 | 0.1129 |
| `DistilBERT` (Text-Only Oracle) | 0.7554 | 0.6617 | 0.7676 | 0.6749 | 0.0984 → **0.0225** | 185 → 59 | 0.1119 |
| `LayoutLMv3` (Text + 2D, Blank Img) | **0.8438** | **0.7800** | — | — | — | — | — |
| `LayoutLMv3` (Multimodal Oracle) | 0.8392 | 0.7704 | **0.8606** | **0.7923** | 0.0608 → **0.0266** | 157 → 95 | **0.0749** |
| `LayoutLMv3` (Multimodal + RapidOCR) | 0.7818 | 0.7312 | 0.7942 | 0.7335 | 0.0861 → **0.0362** | 146 → 73 | 0.0832 |

*(Note: 5-seed tabular mean ± std confirmed seed 42 optimism: `TorchMLP` val Macro F1 `0.6122 ± 0.0104`, `RandomForest` `0.6265 ± 0.0067`; inverse-frequency class weighting degraded `TorchMLP` Macro F1 to `0.5952 ± 0.0125` and ECE to `0.0666`.)*

**Key Findings (`H1`)**: (1) Adding 2D layout boosts test Macro F1 by `+11.74` points over text-only `DistilBERT` (`0.6749 -> 0.7923`) and cuts AURC by `33%` (`0.1119 -> 0.0749`). (2) Replacing oracle words/boxes with `RapidOCR` drops test `LayoutLMv3` accuracy by `-6.64` points (`0.8606 -> 0.7942`), Macro F1 by `-0.0588` (`0.7923 -> 0.7335`), and worsens `ECE` by `+41.6%` (`0.0608 -> 0.0861`). (3) Frozen validation-fitted Temperature Scaling (`T=1.4886` DistilBERT; `T=1.3339` LayoutLMv3) consistently slices test `ECE` by `56%–77%` (`0.0984 -> 0.0225`; `0.0861 -> 0.0362`) and halves high-confidence errors (`185 -> 59`; `146 -> 73`).

### 8.2 Evidence Retrieval & Document QA Hallucination Exposure

On form QA, questions (`"DATE:"`) and answers (`"12/10/96"`) occupy disjoint regions. Pure lexical/dense retrievers retrieve the question box (`0.1473` BM25, `0.2517` MiniLM `Recall@5` on oracle test), whereas spatial 2-neighbor expansion raises oracle test `Recall@5` to **`0.4675`** (`Evidence IoU@5 = 0.4568`; `0.4247` on RapidOCR test).

Table 2 reveals the accuracy-versus-hallucination paradox on QA (`N=651` val / `N=898` test).

| QA Model | Context | Val Ans ANLS | Val Unsupp (Raw) | Test Ans EM | Test Ans ANLS | Test Unsupp (Raw) | Test Unsupp (`Conf>=0.5`) | Latency (ms/q) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `RoBERTa-SQuAD2` | `dense_spatial` (Oracle) | 0.1118 | **4.39%** | 0.1267 | 0.1479 | **4.14%** | **2.87%** | 34.5 |
| `RoBERTa-SQuAD2` | `dense_spatial` (RapidOCR) | 0.1020 | 3.95% | 0.0908 | 0.1316 | 3.82% | 2.55% | **32.9** |
| `LayoutLM-DocQA` | `dense_spatial` (Oracle) | 0.2384 | 30.70% | 0.2928 | 0.3181 | 30.25% | 28.03% | 34.3 |
| `LayoutLM-DocQA` | `dense_spatial` (RapidOCR) | 0.2052 | 31.58% | 0.2003 | 0.2587 | 32.17% | 31.85% | 32.7 |
| `LayoutLM-DocQA` | `full_page` (Oracle) | **0.6065** | 63.60% | **0.5120** | **0.5648** | 62.42% | 56.37% | 110.6 |
| `LayoutLM-DocQA` | `full_page` (RapidOCR) | — | — | 0.3356 | 0.4414 | 55.41% | 49.68% | 112.7 |

Unverified full-page `LayoutLM-DocQA` maximizes coverage (`97.95%` Oracle test) and ANLS (`0.5648`), yet fabricates non-empty answers on `55.41%–62.42%` of unanswerable queries—confirming `VRD-UQA` [P013] and `AbstentionBench` [P010] findings in a lightweight encoder setting.

### 8.3 Calibrated Selective Answering (`H2`, `H3`) on Locked Held-Out Test Split

Table 3 compares frozen selective reliability strategies evaluated once on all `898` held-out test queries (`584` answerable, `314` unanswerable). All parameters (`T`, `LogisticRegression` weights) were frozen from the 30-doc validation split.

| Test Track | Method | Rel. ECE ↓ | Brier ↓ | NLL ↓ | AURC ↓ | AUROC ↑ | Risk@30% ↓ | Unsup@30% ↓ | Risk@50% ↓ | Unsup@50% ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Oracle | `1_base_confidence` | 0.3401 | 0.3293 | 1.6216 | 0.3825 | 0.8129 | 0.3256 | 13.38% | 0.3868 | 23.89% |
| Oracle | `2_temperature_scaling` | 0.1624 | 0.2138 | 0.6078 | 0.3825 | 0.8129 | 0.3053 | 10.19% | 0.3913 | 23.89% |
| Oracle | `3_confidence_calibrator` | **0.0126** | 0.1789 | 0.5166 | 0.3824 | 0.8154 | 0.3129 | 11.78% | 0.3920 | 23.89% |
| Oracle | `4_verification_only` | 0.0180 | 0.1141 | 0.3447 | 0.3196 | **0.9923** | 0.1852 | **0.00%** | **0.2739** | **0.00%** |
| **Oracle** | **`5_trustdoc_multi_signal`** | 0.0154 | **0.1118** | **0.3366** | **0.3062** | 0.9864 | **0.1673** | **0.00%** | 0.2829 | **0.00%** |
| RapidOCR | `1_base_confidence` | 0.3326 | 0.3399 | 1.7285 | 0.4322 | 0.7915 | 0.3835 | 16.24% | 0.4442 | 24.20% |
| RapidOCR | `2_temperature_scaling` | 0.1613 | 0.2122 | 0.6060 | 0.4322 | 0.7915 | 0.3273 | 10.83% | 0.4427 | 23.57% |
| RapidOCR | `3_confidence_calibrator` | **0.0194** | 0.1638 | 0.4775 | 0.4326 | 0.7875 | 0.3631 | 13.38% | 0.4390 | 23.57% |
| RapidOCR | `4_verification_only` | 0.0251 | 0.1498 | 0.4436 | 0.4430 | **0.9390** | **0.3210** | **0.32%** | 0.4418 | **3.50%** |
| **RapidOCR** | **`5_trustdoc_multi_signal`** | 0.0275 | **0.1420** | **0.4218** | **0.4206** | 0.9050 | 0.3213 | **0.32%** | **0.4071** | 5.73% |

**Three-Way Operational Triage (`tau_low=0.35, tau_high=0.65`) on Held-Out Test**:
- **Oracle**: `ANSWER` (`329` / `36.64%`) achieves `79.33%` valid precision with **`0.00%`** unanswerable leaks; `REVIEW` (`131` / `14.59%`) holds `49.62%` precision (`0.00%` unans); `ABSTAIN` (`438` / `48.78%`) isolates `71.69%` unanswerable queries.
- **RapidOCR (frozen estimator)**: `ANSWER` (`182` / `20.27%`) achieves **`74.18%`** valid precision with only **`1 / 182` (`0.55%`)** unanswerable leak; `REVIEW` (`207` / `23.05%`) yields `50.24%` valid precision (`4.83%` unans); `ABSTAIN` (`509` / `56.68%`) traps `59.53%` unanswerable queries and catches `123` high-confidence (`>=0.6`) unanswerable hallucinations.

### 8.4 Resource-Efficient LoRA & Edge Profiling (`H4`)

On validation (`N=1,517`), pure-PyTorch LoRA (`r=8, alpha=16`) reduces trainable parameters in `DistilBERT` (`66.51M -> 150,532`, `0.23%`) and `LayoutLMv3` (`125.62M -> 297,988`, `0.24%`), cuts `LayoutLMv3` CPU training time by `25%` (`1,257.4s -> 938.7s`), merges identically (`max_merge_prob_diff <= 6e-6`), and drastically lowers `DistilBERT` overconfidence (`ECE 0.1284 -> 0.0242`), trading `1.6–3.6` accuracy points (`0.8438 -> 0.8280` LayoutLMv3; `0.7554 -> 0.7198` DistilBERT). End-to-end CPU `TrustDocPipeline` latency averages `2.63s` on an answerable query (`1.55s` RapidOCR + `0.12s` LayoutLM-DocQA + `0.96s` NLI/Verification + `4.3 ms` Reliability Policy) and `1.58s` when NLI is bypassed on empty abstentions.

---

## 9. Ablation Studies

### 9.1 Leave-One-Group-Out Signal Ablations (Validation 5-Fold `GroupKFold`, RapidOCR)
- **Full `TrustDoc` (`14` signals)**: `Brier = 0.1521`, `NLL = 0.4498`, `AURC = 0.4064`, `AUROC = 0.9517`, `Unsupp@50% = 3.51%`.
- **Drop `evidence_relevance`**: Unanswerable `AUROC` plunges (`0.9517 -> 0.8950`) and `Unsupp@50%` jumps **3.6x** (`3.51% -> 12.72%`).
- **Drop `base_uncertainty` or `spatial_grounding`**: Causes the sharpest `AURC` drops (`0.4064 -> 0.4245` and `0.4214`), proving that QA logit confidence and 2D key-value geometry provide non-redundant signal.
- **Drop `nli_consistency`**: Worsens both `ECE` (`0.0281 -> 0.0342`), `AURC` (`0.4064 -> 0.4156`), and `Unsupp@50%` (`3.51% -> 4.39%`).

### 9.2 Synthetic Scan Degradation Stress Test
Under synthetic corruptions (`10` validation docs), `downscale_2.0` (`sharpness 5773.6 -> 107.3`) drops `LayoutLMv3 + RapidOCR` Macro F1 (`0.7601 -> 0.4406`) and triples `ECE` (`0.0505 -> 0.2123`), demonstrating that image sharpness and OCR confidence track reliability collapse.

---

## 10. Discussion & Error Analysis

The empirical progression across `RQ1`–`RQ6` demonstrates that predictive capacity alone is insufficient for trustworthy document understanding: while 2D layout raises entity Macro F1 (`0.6749 -> 0.7923`) and full-page DocQA raises ANLS (`0.5648`), unverified extractors fail overconfidently when fields are missing or OCR noise distorts punctuation (`question -> answer` errors double `81 -> 151`). Quantitative inspection on held-out test QA (`898` queries) clarifies why multi-signal verification succeeds and where remaining failures arise:
1. **Hallucination Suppression**: TrustDoc caught `123` unanswerable predictions carrying `>=0.6` raw confidence (e.g., `82250337_0338_unans_24`, *"Steel tips?" -> "FULLS"* at `0.999996` raw conf downgraded to `0.2057` `ABSTAIN`).
2. **Single Leak Mechanism**: The sole unanswerable leak into `ANSWER` (`83772145_unans_266`, *"Pages (Including cover page)?" -> "3"*, `0.7120`) occurred because the target document legitimately contained a generic page-count line absent from verbatim swap strings.
3. **False Abstentions (`42` correct answerable items in `ABSTAIN`)**: Driven primarily by short/repeated form keys causing spatial anchor collisions (`"Date?"` `proximity = 0.0474`) and pipe-concatenated NLI formatting misfires on hyphenated telephone/fax strings (`82092117_q_4`, `nli_margin = -0.9687`).

---

## 11. Limitations

1. **Single-Dataset Structural Domain**: Empirical validation covers FUNSD scanned English forms (`199` pages); cross-domain generalization to dense tables, charts, or multi-page PDFs (DocVQA, MMDocRAG) requires further benchmarking.
2. **Coverage Ceiling Under Unanswerability**: When `35%` of queries are truly unanswerable, maximum valid coverage is `65%`; demanding `>=70%` coverage necessarily forces inclusion of abstained unanswerable inputs (`Risk@70% = 0.5491–0.6102`).
3. **Verbalization Sensitivity in Off-the-Shelf NLI**: Unfinetuned `nli-deberta-v3-small` sometimes penalizes alphanumeric codes/fax numbers in flat `|`-separated OCR premises (`471` `weak_nli_evidence_support` flags).
4. **Sequential CPU OCR Overhead**: RapidOCR (`~1.12–1.55 s/page`) dominates end-to-end runtime (`~59%` of query latency), though caching amortizes repeated queries over the same document.

---

## 12. Conclusion

We presented **TrustDoc**, a reproducible, Apple-Silicon-ready document intelligence architecture demonstrating that calibrated multi-signal verification substantially outperforms raw softmax confidence, Temperature Scaling, and confidence-only calibrators on unreliable scanned forms. Across validation and a locked `50`-document FUNSD test benchmark (`898` QA queries), TrustDoc reduces reliability calibration error by `>91%`, achieves `0.905–0.986` unanswerable detection AUROC, isolates `74.18%–79.33%` valid answer precision in the automated `ANSWER` tier with `0.00%–0.55%` unanswerable leaks, and demonstrates that compact LoRA-adapted and NLI-verified pipelines enable auditable document AI without cloud-scale MLLMs. Future work will extend TrustDoc with table-aware premise linearization, fine-tuned form-domain NLI verifiers, and multi-page DocVQA/VRD-UQA generalization.

---

## References

- **[P001]** G. Jaume, H. K. Ekenel, and J.-P. Thiran, "FUNSD: A Dataset for Form Understanding in Noisy Scanned Documents," *ICDAR OST Workshop*, 2019. https://arxiv.org/abs/1905.13538
- **[P002]** Y. Xu, M. Li, L. Cui, S. Huang, F. Wei, and M. Zhou, "LayoutLM: Pre-training of Text and Layout for Document Image Understanding," *ACM SIGKDD (KDD)*, 2020. https://arxiv.org/abs/1912.13318
- **[P003]** M. Mathew, D. Karatzas, and C. V. Jawahar, "DocVQA: A Dataset for VQA on Document Images," *IEEE/CVF WACV*, 2021. https://arxiv.org/abs/2007.00398
- **[P004]** Y. Huang, T. Lv, L. Cui, Y. Lu, and F. Wei, "LayoutLMv3: Pre-training for Document AI with Unified Text and Image Masking," *ACM Multimedia (ACM MM)*, 2022. https://arxiv.org/abs/2204.08387
- **[P005]** G. Kim et al., "OCR-free Document Understanding Transformer (Donut)," *ECCV*, 2022. https://arxiv.org/abs/2111.15664
- **[P006]** C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, "On Calibration of Modern Neural Networks," *ICML*, 2017. https://arxiv.org/abs/1706.04599
- **[P007]** A. Kamath, R. Jia, and P. Liang, "Selective Question Answering under Domain Shift," *ACL*, 2020. https://arxiv.org/abs/2006.09462
- **[P008]** E. J. Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models," *ICLR*, 2022. https://arxiv.org/abs/2106.09685
- **[P009]** K. Dong et al., "MMDocRAG: Benchmarking Retrieval-Augmented Multimodal Generation for Document Question Answering," *NeurIPS (Datasets and Benchmarks)*, 2025. DOI: `10.52202/085713-0619`. https://arxiv.org/abs/2505.16470
- **[P010]** P. Kirichenko, M. Ibrahim, K. Chaudhuri, and S. J. Bell, "AbstentionBench: Reasoning LLMs Fail on Unanswerable Questions," *NeurIPS (Datasets and Benchmarks)*, 2025. https://papers.neurips.cc/paper_files/paper/2025/file/fb122bfc3f0127a94ded048b5b03496f-Paper-Datasets_and_Benchmarks_Track.pdf
- **[P011]** X. Feng et al., "DocScope: Benchmarking Verifiable Reasoning for Trustworthy Long-Document Understanding," *NeurIPS (Evaluations and Datasets)*, 2026. https://arxiv.org/abs/2605.08888
- **[P012]** L. De Grandis et al., "DocAttriBench: Benchmarking Answer Grounding in Document Visual Question Answering," *BMVC*, 2026. https://arxiv.org/abs/2609.20574
- **[P013]** D. Napolitano, L. Cagliero, and F. Battiloro, "Benchmarking Visual LLMs Resilience to Unanswerable Questions on Visually Rich Documents," *AAAI*, 2026. https://ojs.aaai.org/index.php/AAAI/article/download/37759/41721
- **[P014]** V. K. Venna et al., "M3Grounder: Mask-Based Multi-Span and Multi-Granular Grounding for Document QA," *CVPR*, 2026. https://openaccess.thecvf.com/content/CVPR2026/papers/Venna_M3Grounder_Mask-Based_Multi-Span_and_Multi-Granular_Grounding_for_Document_QA_CVPR_2026_paper.pdf
