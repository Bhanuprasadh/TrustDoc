# TrustDoc — Experiment Log

Machine-readable source of truth: [experiment_log.csv](file:///Users/bhanuprasadh/Desktop/KLU-M_Tech/1-2/DL-NLP/trustworthy_ai/research/experiments/experiment_log.csv)

## FUNSD Entity Classification Baselines (Validation Split, N = 1,517)

All experiments below use the same document-level FUNSD split (`119` train / `30` validation documents, seed `42`), oracle ground-truth entity text and bounding boxes, and 20 Z-score standardized handcrafted features. The 50-document official test split remains untouched.

| Experiment ID | Model | Params / Config | Val Acc | Macro F1 | Weighted F1 | Val Loss | ECE (10 bins) | Brier | High-Conf Errors (>=0.9) | Runtime (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Majority Baseline | Constant majority (`question`) | — | 0.4562 | 0.1566 | — | — | — | — | — | — |
| `FUNSD-LOGREG-001` | Logistic Regression | L-BFGS, `C=1.0`, `max_iter=1000` | 0.6823 | 0.5053 | 0.6461 | 0.8088 | 0.0649 | 0.4504 | 20 | 0.0714 |
| `FUNSD-RF-001` | Random Forest | `100` trees, `n_jobs=1` | **0.7363** | **0.6260** | **0.7198** | 0.8603 | 0.0380 | **0.3736** | 32 | 0.7175 |
| `FUNSD-NUMPY-MLP-001` | NumPy MLP (`20-64-32-4`) | 3,556 params, SGD lr=0.01, best ep 92 | 0.7205 | 0.6223 | 0.7086 | **0.7324** | **0.0293** | 0.4067 | 25 | 1.0124 |
| `FUNSD-TORCH-MLP-001` | PyTorch MLP (`20-64-32-4`) | 3,556 params, NumPy init transfer, best ep 92 | 0.7205 | 0.6223 | 0.7086 | 0.7326 | 0.0305 | 0.4069 | 26 | 1.5537 |
| `FUNSD-TORCH-MLP-WEIGHTED-001` | PyTorch MLP (balanced weights) | 3,556 params, inverse-freq weights, best ep 90 | 0.6796 | 0.6066 | 0.6833 | 0.8140 | 0.0578 | 0.4485 | **18** | 1.5496 |

## Key Observations & Limitations

1. **Framework Equivalence**: `FUNSD-TORCH-MLP-001` reproduces `FUNSD-NUMPY-MLP-001` accuracy (`0.7205`) and macro F1 (`0.6223`) identically, confirming exact forward/backward/SGD equivalence (tiny ECE/loss drift stems from float32 precision).
2. **Feature Ceiling**: Random Forest (`0.6260` macro F1) and MLP (`0.6223` macro F1) perform similarly on the 20 handcrafted scalar features, confirming that surface lexical/spatial features saturate without pretrained semantic or contextual representations.
3. **Class-Weighting Trade-Off (`FUNSD-TORCH-MLP-WEIGHTED-001`)**: Inverse-frequency weighting increased macro recall (`0.5863` → `0.6212`) and Header recall (`0.3113` → `0.5283`), but reduced Header precision (`0.7174` → `0.3810`), overall macro F1 (`0.6223` → `0.6066`), and worsened calibration (`ECE`: `0.0305` → `0.0578`).
4. **High-Confidence Errors**: Even the best-calibrated baseline (`FUNSD-NUMPY-MLP-001`, ECE `0.0293`) produced `25` incorrect predictions with confidence `>= 0.90` out of `250` high-confidence predictions (`10.0%` error rate), motivating evidence verification and dedicated calibration/selective prediction.
5. **Methodological Limitations**: Single random seed (`42`), oracle inputs, and shared validation split for both checkpoint selection and reliability evaluation.

## Multi-Seed Baseline Suite (5 Seeds: 42, 123, 456, 789, 1024)

Configuration: [multiseed_baselines.yaml](file:///Users/bhanuprasadh/Desktop/KLU-M_Tech/1-2/DL-NLP/trustworthy_ai/configs/experiments/multiseed_baselines.yaml) (`N = 1,517` validation entities, mean ± std across 5 seeds).

| Model | Val Acc | Macro F1 | ECE (10 bins) | Brier | NLL | AURC | Risk @ 50% Cov | Risk @ 80% Cov | High-Conf Errors (>=0.9) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.6823 ± 0.0000 | 0.5053 ± 0.0000 | 0.0649 ± 0.0000 | 0.4504 ± 0.0000 | 0.8088 ± 0.0000 | 0.2080 ± 0.0000 | 0.2071 ± 0.0000 | 0.2558 ± 0.0000 | 20.0 ± 0.0 |
| Random Forest (100 trees) | **0.7384 ± 0.0042** | **0.6265 ± 0.0067** | **0.0383 ± 0.0046** | **0.3713 ± 0.0021** | 0.8543 ± 0.0744 | **0.1310 ± 0.0022** | **0.1153 ± 0.0042** | **0.1948 ± 0.0043** | 29.4 ± 1.9 |
| PyTorch MLP (`20-64-32-4`) | 0.7192 ± 0.0045 | 0.6122 ± 0.0104 | 0.0431 ± 0.0086 | 0.4130 ± 0.0045 | **0.7503 ± 0.0114** | 0.1703 ± 0.0033 | 0.1696 ± 0.0078 | 0.2345 ± 0.0031 | 37.2 ± 6.6 |
| PyTorch MLP (balanced) | 0.6659 ± 0.0137 | 0.5952 ± 0.0125 | 0.0666 ± 0.0131 | 0.4712 ± 0.0150 | 0.8529 ± 0.0247 | 0.2069 ± 0.0118 | 0.2101 ± 0.0186 | 0.2890 ± 0.0156 | **19.2 ± 4.5** |

### Multi-Seed Insights

- **Seed 42 Optimism**: Seed `42` gave `torch_mlp` `0.6223` Macro F1 and `0.0305` ECE, whereas the 5-seed mean is `0.6122 ± 0.0104` Macro F1 and `0.0431 ± 0.0086` ECE, demonstrating why multi-seed reporting is mandatory.
- **Calibration vs Selective Ranking**: Although `torch_mlp` achieves lower NLL (`0.7503 ± 0.0114`), Random Forest achieves a much lower AURC (`0.1310 ± 0.0022` vs `0.1703 ± 0.0033`) and lower selective risk at 50% (`0.1153` vs `0.1696`) and 80% coverage (`0.1948` vs `0.2345`).

## FUNSD OCR Baseline (`FUNSD-OCR-001`, RapidOCR ONNX)

Configuration: [funsd_ocr_extraction.yaml](file:///Users/bhanuprasadh/Desktop/KLU-M_Tech/1-2/DL-NLP/trustworthy_ai/configs/experiments/funsd_ocr_extraction.yaml) (`119` train + `30` validation FUNSD docs; `50` test docs untouched).

| Split | Docs | Non-Empty Entities | Entity Recall | Entity Text Sim (ANLS) | Entity Exact Match | Mean Best IoU | Mean OCR Conf | Mean Time/Page (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Train | 119 | 5,774 | 0.9611 | 0.7857 | 0.3610 | 0.5762 | 0.9481 | 1.1025 |
| Validation | 30 | 1,485 | 0.9457 | 0.8052 | 0.4059 | 0.5848 | 0.9516 | 1.2222 |

### OCR Findings

- **OCR Overconfidence vs Exact Match**: While RapidOCR reports `0.9516` mean line confidence on validation (`low_conf_ratio = 0.0210`), exact normalized entity text match is `0.4059` (`ANLS = 0.8052`) and `5.43%` of non-empty entities (`78 / 1,485`) have no overlapping OCR detection.
- **Implication**: Downstream models and TrustDoc reliability estimators cannot treat OCR confidence or OCR outputs as infallible; OCR-vs-oracle ablations in Phase 5 are empirically justified.

## Phase 5 — NLP, LayoutLMv3 Modality Ablations & OCR Degradation

Configuration: [funsd_modality_ablations.yaml](file:///Users/bhanuprasadh/Desktop/KLU-M_Tech/1-2/DL-NLP/trustworthy_ai/configs/experiments/funsd_modality_ablations.yaml) (`N = 1,517` validation entities across `30` documents; `50` test documents untouched).

| Experiment ID | Model / Modality | Params | Val Acc | Macro F1 | ECE (10 bins) | Brier | AURC | High-Conf Errors (>=0.9) | Train (s) | Inf (ms/doc) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `FUNSD-SPATIAL-MLP-001` | TorchMLP (8 spatial, seed 42 / 5-seed) | 2,788 | 0.6249 (0.6177±0.0044) | 0.5096 (0.5076±0.0036) | 0.0346 (0.0368±0.0107) | 0.5145 | 0.2626 (0.2788±0.0119) | 5 | 2.05 | <0.01 |
| `FUNSD-TEXT-ONLY-DISTILBERT-001` | DistilBERT (text-only doc context) | 66.37M | 0.7554 | 0.6617 | 0.1284 | 0.3871 | 0.1268 | 158 | 213.67 (MPS) | 39.52 |
| `FUNSD-LAYOUTLMV3-NOIMG-001` | LayoutLMv3 (text + 2D layout, blank img) | 125.33M | **0.8438** | **0.7800** | 0.0679 | **0.2253** | **0.0518** | 71 | 1,257.40 (CPU) | 203.10 |
| `FUNSD-LAYOUTLMV3-ORACLE-001` | LayoutLMv3 (multimodal oracle) | 125.33M | 0.8392 | 0.7704 | 0.0661 | 0.2474 | 0.0609 | 85 | 1,234.27 (CPU) | 199.73 |
| `FUNSD-LAYOUTLMV3-OCR-001` | LayoutLMv3 (multimodal + RapidOCR) | 125.33M | 0.7818 | 0.7312 | 0.0945 | 0.3329 | 0.0994 | 104 | — (eval) | 250.91 |

### Key Modality & Reliability Findings (`H1` & `H4`)

1. **Multimodal Layout Dominates (`H1`)**: Adding 2D layout representations (`LayoutLMv3`) improved validation Macro F1 from `0.5096` (spatial-only) and `0.6617` (text-only DistilBERT) to `0.7800` / `0.7704`, while reducing selective risk (`AURC`) from `0.1268` to `0.0518` / `0.0609`.
2. **Transformer Overconfidence (`Guo et al.`)**: Fine-tuning 66M-parameter DistilBERT on 119 documents caused severe overconfidence (`mean confidence = 0.8816` vs `0.7554` accuracy, `ECE = 0.1284`, `158` errors at confidence `>= 0.9`).
3. **Real OCR Degradation (`Oracle -> RapidOCR`)**: Switching `LayoutLMv3` from oracle text/boxes to `RapidOCR` reduced accuracy by `-5.74` points (`0.8392` → `0.7818`) and Macro F1 by `-0.0392` (`0.7704` → `0.7312`), while increasing `ECE` by `+43%` (`0.0661` → `0.0945`), `AURC` by `+63%` (`0.0609` → `0.0994`), and high-confidence errors (`85` → `104`).
4. **Blank vs Real Image**: With 119 training forms and 8 epochs, blank-image `LayoutLMv3` (`0.7800` F1) slightly edged out real-image `LayoutLMv3` (`0.7704` F1), indicating raw scan pixels add variance at small sample sizes when oracle boxes are provided.
5. **Apple M1 Hardware Profile (`H4`)**: `DistilBERT` trained on M1 MPS (`213.7s`), whereas 125M-parameter `LayoutLMv3` (512 text + 197 image tokens) exceeded M1 Metal command-buffer memory (`kIOGPUCommandBufferCallbackErrorOutOfMemory`) on MPS and required CPU execution (`~1,234s` train, `~200–251 ms/doc` inference).

## Phase 6–7 — Evidence Retrieval & Document QA Baselines (`FUNSD-RETRIEVAL-QA-001`)

Configuration: [funsd_retrieval_and_qa.yaml](file:///Users/bhanuprasadh/Desktop/KLU-M_Tech/1-2/DL-NLP/trustworthy_ai/configs/experiments/funsd_retrieval_and_qa.yaml) (`651` validation queries across `30` FUNSD docs: `423` answerable `question -> answer` links, `228` cross-document unanswerable queries; `50` test docs untouched).

### Evidence Retrieval (`N = 423` Answerable Queries)

| Source | Retriever | Recall@1 | Recall@3 | Recall@5 | Evidence IoU@5 | MRR |
|---|---|---:|---:|---:|---:|---:|
| Oracle | `bm25` | 0.0095 | 0.0733 | 0.1229 | 0.0813 | 0.0474 |
| Oracle | `tfidf_char` | 0.0118 | 0.0662 | 0.1135 | 0.0863 | 0.0463 |
| Oracle | `dense_minilm` | 0.0095 | 0.1229 | 0.2080 | 0.1714 | 0.0775 |
| Oracle | `bm25_spatial` | 0.0095 | 0.2317 | 0.3688 | 0.3288 | 0.1219 |
| Oracle | `dense_spatial` | 0.0095 | **0.2482** | **0.3853** | **0.3431** | **0.1326** |
| RapidOCR | `bm25` | 0.0780 | 0.1489 | 0.1868 | 0.0851 | 0.1186 |
| RapidOCR | `tfidf_char` | **0.0993** | 0.1891 | 0.2435 | 0.1047 | 0.1513 |
| RapidOCR | `dense_minilm` | 0.0946 | 0.2128 | 0.3144 | 0.1537 | 0.1707 |
| RapidOCR | `bm25_spatial` | 0.0780 | 0.2317 | 0.3191 | 0.1725 | 0.1576 |
| RapidOCR | `dense_spatial` | 0.0946 | **0.2719** | **0.3759** | **0.1954** | **0.1909** |

### Document QA (`423` Answerable / `228` Unanswerable Queries)

| QA Model | Source | Context | Ans EM | Ans F1 | Ans ANLS | Unsupported Rate (Raw) | Unsupported @ Conf>=0.5 | Latency (ms/q) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `roberta_squad2` | Oracle | `bm25_spatial` | 0.0946 | 0.1570 | 0.1042 | **0.0219** | **0.0132** | 37.20 |
| `roberta_squad2` | Oracle | `dense_spatial` | 0.1087 | 0.1633 | 0.1118 | 0.0439 | 0.0351 | **31.64** |
| `roberta_squad2` | RapidOCR | `dense_spatial` | 0.0827 | 0.1504 | 0.1020 | 0.0395 | 0.0307 | 31.67 |
| `layoutlm_docqa` | Oracle | `dense_spatial` | 0.2435 | 0.2555 | 0.2384 | 0.3070 | 0.2632 | 33.85 |
| `layoutlm_docqa` | RapidOCR | `dense_spatial` | 0.1868 | 0.2340 | 0.2052 | 0.3158 | 0.2895 | 31.98 |
| `layoutlm_docqa` | Oracle | `full_page_oracle` | **0.5768** | **0.6245** | **0.6065** | 0.6360 | 0.5395 | 101.46 |

### Retrieval & QA Findings

1. **Spatial Neighborhood Retrieval is Essential on Forms**: Pure text retrievers match the question field (`"DATE:"`) instead of the separate answer field (`"8/14/98"`), yielding `0.1229–0.2080` `Recall@5` on oracle regions; adding spatial neighbor expansion nearly doubles/triples `Recall@5` to `0.3853` (`dense_spatial`).
2. **Accuracy-vs-Abstention Paradox (`H2` Motivation)**: Giving `LayoutLM-DocQA` full-page 2D layout raises answerable `ANLS` to `0.6065` (`EM = 0.5768`), **but explodes the unanswerable hallucination rate to `63.60%` (`53.95%` even at confidence `>= 0.5`)**—directly reproducing the `VRD-UQA` / `AbstentionBench` failure mode on FUNSD and proving the urgent need for Phase 8–9 evidence verification and calibrated selective answering.

## Phase 8–9 — Evidence Verification, Calibration, Selective Policy & Robustness (`TRUSTDOC-VERIFICATION-SELECTIVE-001`)

Configuration: [trustdoc_verification_and_selective.yaml](file:///Users/bhanuprasadh/Desktop/KLU-M_Tech/1-2/DL-NLP/trustworthy_ai/configs/experiments/trustdoc_verification_and_selective.yaml) (5-fold document-level `GroupKFold` across `651` validation QA queries over `30` FUNSD docs; zero leakage).

### Track 1 — `LayoutLM-DocQA` Full-Page Oracle (Out-of-Fold Selective QA)

| Method | Rel. ECE | Brier | NLL | AURC | Answerable AUROC | Risk @ 30% | Unsupp @ 30% | ANLS @ 30% | Risk @ 50% | Unsupp @ 50% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1_base_confidence` | 0.3188 | 0.3125 | 1.4723 | 0.3291 | 0.8957 | 0.2659 | 0.0789 | 0.7643 | 0.3460 | 0.1360 |
| `2_temperature_scaling` | 0.1446 | 0.2053 | 0.5890 | 0.3377 | 0.8941 | 0.2095 | 0.0307 | 0.7915 | 0.3482 | 0.1360 |
| `3_confidence_calibrator_only` | 0.0397 | 0.1746 | 0.5081 | 0.3970 | 0.8794 | 0.3333 | 0.0702 | 0.7007 | 0.3394 | 0.1184 |
| `4_verification_signals_only` | **0.0262** | 0.1206 | 0.3687 | 0.3429 | **0.9948** | 0.1970 | **0.0000** | 0.7830 | **0.2607** | **0.0000** |
| **`5_trustdoc_multi_signal`** | 0.0339 | **0.1202** | **0.3646** | **0.3186** | 0.9929 | **0.1717** | **0.0000** | **0.8110** | 0.2943 | **0.0000** |

### Track 2 — `LayoutLM-DocQA` Full-Page RapidOCR (Out-of-Fold Selective QA)

| Method | Rel. ECE | Brier | NLL | AURC | Answerable AUROC | Risk @ 30% | Unsupp @ 30% | ANLS @ 30% | Risk @ 50% | Unsupp @ 50% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1_base_confidence` | 0.3673 | 0.3500 | 1.6693 | **0.3953** | 0.8643 | 0.3333 | 0.0833 | 0.6328 | 0.4000 | 0.1754 |
| `2_temperature_scaling` | 0.1628 | 0.2193 | 0.6231 | 0.4050 | 0.8621 | 0.3069 | 0.0526 | **0.6481** | 0.4212 | 0.2018 |
| `3_confidence_calibrator_only` | 0.0581 | 0.1747 | 0.5095 | 0.4596 | 0.8461 | 0.4069 | 0.0877 | 0.5786 | 0.3982 | 0.1754 |
| `4_verification_signals_only` | 0.0287 | 0.1628 | 0.4714 | 0.4389 | **0.9589** | 0.3731 | **0.0000** | 0.5505 | 0.4006 | **0.0263** |
| **`5_trustdoc_multi_signal`** | **0.0281** | **0.1521** | **0.4498** | 0.4064 | 0.9517 | **0.3030** | 0.0044 | 0.6165 | **0.3879** | 0.0351 |

### Three-Way Policy (`ANSWER / REVIEW / ABSTAIN`, `tau_low=0.35, tau_high=0.65`)

- **Oracle QA**: `ANSWER` (`38.9%`, `78.26%` valid precision, `0.00%` unanswerable); `REVIEW` (`17.1%`, `47.75%` valid precision, `0.00%` unanswerable); `ABSTAIN` (`44.1%`, `79.44%` truly unanswerable).
- **RapidOCR QA**: `ANSWER` (`25.8%`, `71.43%` valid precision, `0.00%` unanswerable); `REVIEW` (`25.2%`, `50.00%` valid precision, `5.49%` unanswerable); `ABSTAIN` (`49.0%`, `68.65%` truly unanswerable).

### Entity OOF Temperature Scaling & Synthetic Scan Degradation (`10` Docs)

- **Entity Temperature Scaling (`LayoutLMv3` blank-img, `N=1,517`)**: Mean `T = 1.3694` reduced `ECE` by **57%** (`0.0679` → `0.0289`), `NLL` (`0.4538` → `0.4248`), and high-confidence errors (`71` → `47`) at constant `84.38%` accuracy.
- **Synthetic Scan Degradation (`RapidOCR + LayoutLMv3`)**:
  - `clean`: Sharpness `5773.6`, OCR conf `0.9540`, Acc `0.8422`, Macro F1 `0.7601`, ECE `0.0505`, AURC `0.0694`.
  - `gaussian_noise_1.5`: OCR conf `0.9449`, Acc `0.8113`, Macro F1 `0.7341`, ECE `0.0652`, AURC `0.0849`.
  - `downscale_2.0`: Sharpness `107.3`, OCR conf `0.6730`, Acc `0.5077`, Macro F1 `0.4406`, ECE `0.2123`, AURC `0.3609`.
  - `blur_2.0`: Sharpness `11.0`, OCR conf `0.4191`, Acc `0.5300`, Macro F1 `0.3449`, ECE `0.1458`, AURC `0.3318`.

## Phase 10–11 — Resource-Efficient LoRA & End-to-End Pipeline Profiling (`FUNSD-EFFICIENCY-LORA-001`)

Configuration: [efficiency_and_lora.yaml](file:///Users/bhanuprasadh/Desktop/KLU-M_Tech/1-2/DL-NLP/trustworthy_ai/configs/experiments/efficiency_and_lora.yaml) (`rank=8`, `alpha=16.0`, `N=1,517` validation entities).

### Full Fine-Tuning vs LoRA (`r=8`) Comparison (`H4`)

| Experiment ID | Backbone | Mode | Trainable Params (%) | Val Acc | Macro F1 | ECE (10 bins) | AURC | Train (s) | Merged Inf (ms/doc) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `FUNSD-TEXT-ONLY-DISTILBERT-001` | DistilBERT | Full FT | 66.37M (100.0%) | **0.7554** | **0.6617** | 0.1284 | **0.1268** | **213.67** (MPS) | **39.52** |
| `FUNSD-DISTILBERT-LORA-001` | DistilBERT | LoRA (`r=8`) | **150,532 (0.23%)** | 0.7198 | 0.5916 | **0.0242** | 0.1593 | 231.37 (CPU) | 45.82 |
| `FUNSD-LAYOUTLMV3-NOIMG-001` | LayoutLMv3 | Full FT | 125.33M (100.0%) | **0.8438** | **0.7800** | 0.0679 | **0.0518** | 1,257.40 (CPU) | 203.10 |
| `FUNSD-LAYOUTLMV3-LORA-001` | LayoutLMv3 | LoRA (`r=8`) | **297,988 (0.24%)** | 0.8280 | 0.6956 | **0.0604** | 0.0747 | **938.70** (CPU) | **200.55** |

### Resource & Calibration Trade-Off Findings (`H4`)

1. **420x–441x Parameter Reduction with Zero Inference Overhead**: LoRA trains only `0.23%–0.24%` of parameters and merges cleanly (`max_merge_prob_diff <= 6e-6`), reducing `LayoutLMv3` CPU training time by `25%` (`1,257.4s → 938.7s`) with zero latency penalty at inference (`200.55 ms/doc`).
2. **LoRA Regularizes Calibration**: Freezing pretrained attention representations eliminated severe Transformer overconfidence on small data (`DistilBERT` ECE fell `5.3x` from `0.1284 → 0.0242`; `LayoutLMv3` ECE improved `0.0679 → 0.0604`), trading `1.6–3.6` accuracy points (`8–11%` relative Macro F1 drop on minority classes).
3. **End-to-End `TrustDocPipeline` Stage Latency (Apple Silicon CPU)**:
   - Answerable query (`1.55s` RapidOCR + `0.12s` LayoutLM-DocQA + `0.96s` Verification/NLI + `0.004s` Reliability Policy = **`2.63s` total**); Unanswerable abstention (`1.39s` OCR + `0.15s` QA + `0.03s` Verification = **`1.58s` total**).


## Phase 12 — Locked Held-Out FUNSD Test Evaluation (`FUNSD-FINAL-TEST-001`)

Configuration: [funsd_final_test.yaml](file:///Users/bhanuprasadh/Desktop/KLU-M_Tech/1-2/DL-NLP/trustworthy_ai/configs/experiments/funsd_final_test.yaml) (`50` official held-out test docs, `2,332` entities, `898` QA queries: `584` answerable + `314` cross-doc unanswerable). All scalers, weights, temperature scalars, and reliability estimators were fitted **strictly on train/validation splits** prior to this single locked test pass.

### A. Held-Out Test OCR & Entity Classification (`2,332` Test Entities)

- **RapidOCR Test Extraction (`2,270` non-empty entities)**: `95.07%` entity detection recall (`2,157 / 2,270`), `0.7668` ANLS, `34.45%` exact match, `0.9400` mean OCR confidence, `1.12 s/page` mean CPU runtime.

| Model | Acc | Macro F1 | Raw ECE | Temp-Scaled ECE (`val T`) | Raw AURC | Raw → Scaled High-Conf Err (`>= 0.9`) |
|---|---:|---:|---:|---:|---:|---:|
| `LogisticRegression` (20 feat) | 0.6810 | 0.5524 | 0.0309 | — | 0.1963 | 42 |
| `TorchMLP` (20-64-32-4) | 0.7200 | 0.6308 | 0.0355 | 0.0349 (`0.9979`) | 0.1438 | 27 → 27 |
| `RandomForest` (20 feat) | 0.7513 | 0.6450 | 0.0280 | — | 0.1129 | 25 |
| `DistilBERT` (Text-Only Oracle) | 0.7676 | 0.6749 | 0.0984 | **0.0225** (`1.4886`) | 0.1119 | 185 → 59 |
| `LayoutLMv3` (Multimodal Oracle) | **0.8606** | **0.7923** | 0.0608 | **0.0266** (`1.3339`) | **0.0749** | 157 → 95 |
| `LayoutLMv3` (Multimodal + RapidOCR) | 0.7942 | 0.7335 | 0.0861 | **0.0362** (`1.3339`) | 0.0832 | 146 → 73 |

### B. Held-Out Test Document Retrieval & QA (`898` Queries)

- **Retrieval (`584` answerable)**: `dense_spatial` (`MiniLM + 2 spatial neighbors`) achieved `0.4675` Oracle `Recall@5` (vs `0.2517` pure dense, `0.1473` BM25) and `0.4247` RapidOCR `Recall@5`.
- **Document QA (`584` ans / `314` unans)**:
  - `RoBERTa-SQuAD2` (`dense_spatial`): Oracle ANLS `0.1479` (RapidOCR `0.1316`), Unsupported `4.14%` (`3.82%`).
  - `LayoutLM-DocQA` (`dense_spatial`): Oracle ANLS `0.3181` (RapidOCR `0.2587`), Unsupported `30.25%` (`32.17%`).
  - `LayoutLM-DocQA` (`full_page`): Oracle EM `0.5120` / ANLS **`0.5648`** (`62.42%` unsupported); RapidOCR EM `0.3356` / ANLS **`0.4414`** (`55.41%` unsupported).

### C. Frozen Selective QA & 3-Way Policy Generalization (`H2`, `H3`)

| Track | Method | ECE ↓ | Brier ↓ | NLL ↓ | AURC ↓ | AUROC ↑ | Risk@30% ↓ | Unsup@30% ↓ | Risk@50% ↓ | Unsup@50% ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Oracle | `1_base_confidence` | 0.3401 | 0.3293 | 1.6216 | 0.3825 | 0.8129 | 0.3256 | 13.38% | 0.3868 | 23.89% |
| Oracle | `2_temperature_scaling` | 0.1624 | 0.2138 | 0.6078 | 0.3825 | 0.8129 | 0.3053 | 10.19% | 0.3913 | 23.89% |
| Oracle | `3_confidence_calibrator_only` | **0.0126** | 0.1789 | 0.5166 | 0.3824 | 0.8154 | 0.3129 | 11.78% | 0.3920 | 23.89% |
| Oracle | `4_verification_signals_only` | 0.0180 | 0.1141 | 0.3447 | 0.3196 | **0.9923** | 0.1852 | **0.00%** | **0.2739** | **0.00%** |
| Oracle | `5_trustdoc_multi_signal` | 0.0154 | **0.1118** | **0.3366** | **0.3062** | 0.9864 | **0.1673** | **0.00%** | 0.2829 | **0.00%** |
| RapidOCR | `1_base_confidence` | 0.3326 | 0.3399 | 1.7285 | 0.4322 | 0.7915 | 0.3835 | 16.24% | 0.4442 | 24.20% |
| RapidOCR | `2_temperature_scaling` | 0.1613 | 0.2122 | 0.6060 | 0.4322 | 0.7915 | 0.3273 | 10.83% | 0.4427 | 23.57% |
| RapidOCR | `3_confidence_calibrator_only` | **0.0194** | 0.1638 | 0.4775 | 0.4326 | 0.7875 | 0.3631 | 13.38% | 0.4390 | 23.57% |
| RapidOCR | `4_verification_signals_only` | 0.0251 | 0.1498 | 0.4436 | 0.4430 | **0.9390** | **0.3210** | **0.32%** | 0.4418 | **3.50%** |
| RapidOCR | `5_trustdoc_multi_signal` (frozen) | 0.0275 | **0.1420** | **0.4218** | **0.4206** | 0.9050 | 0.3213 | **0.32%** | **0.4071** | 5.73% |

- **3-Way Operational Triage (`RapidOCR`, frozen estimator)**: `ANSWER` (`182` queries, `20.27%`) hits **`74.18%` valid answer precision** with only **`0.55%` (`1/182`) unanswerable leaks**; `REVIEW` (`207`, `23.05%`) yields `50.24%` valid precision; `ABSTAIN` (`509`, `56.68%`) isolates **`59.53%` unanswerable** queries and catches `123` high-confidence hallucinations (`raw conf >= 0.6`).
- Detailed case-level diagnosis is recorded in [funsd_test_error_analysis.md](file:///Users/bhanuprasadh/Desktop/KLU-M_Tech/1-2/DL-NLP/trustworthy_ai/research/error_analysis/funsd_test_error_analysis.md).


## Phase 15 — Structure-Aware LoRA-NLI Verification, Deep Uncertainty & Zero-Shot OOD Conformal Evaluation (`TRUSTDOC-LORA-NLI-001`, `TRUSTDOC-CONFORMAL-OOD-001`)

Configuration: [deep_uncertainty_conformal_and_ood.yaml](file:///Users/bhanuprasadh/Desktop/KLU-M_Tech/1-2/DL-NLP/trustworthy_ai/configs/experiments/deep_uncertainty_conformal_and_ood.yaml).

### A. Structure-Aware Rank-8 LoRA NLI Adaptation (`TRUSTDOC-LORA-NLI-001`)

- Strictly partitioned inside FUNSD's `119` training documents (`101` train / `18` internal dev docs; `2,602` train pairs, `453` dev pairs; validation/test/CORD/DocVQA completely untouched).
- Updated **`149,763 / 142,044,675` (`0.1054%`)** parameters on `cross-encoder/nli-deberta-v3-small` (`query_proj`, `value_proj`, classifier) for `941.6s` on CPU, achieving **`0.8723`** best internal dev AUROC and merging cleanly into `artifacts/models/lora_nli_verifier`.

### B. FUNSD Validation Ablations & MC Dropout Comparison (`N=651` RapidOCR)

- **`6_structured_lora_nli_linear`**: Cuts Brier (`0.1521 -> 0.1475`), NLL (`0.4498 -> 0.4415`), AURC (`0.4064 -> 0.3955`), Risk@30% (`0.3030 -> 0.2778`), and Risk@50% (`0.3879 -> 0.3742`) relative to unfinetuned pipe NLI (`ECE = 0.0298`).
- **`8_structured_lora_nli_ensemble`** (5-member `14->32->16->1` GELU MLP deep ensemble + internal 20% holdout temp scaling): Highest validation unanswerable AUROC (**`0.9577`**), lowest Risk@30% (**`0.2602`**), and lowest Unsupp@50% (**`2.63%`** vs `17.54%` base).
- **MC Dropout (`T=5` passes, 200-query val subset)**: MC Dropout inverse entropy reduces ECE (`0.3440 -> 0.1687`) yet degrades ranking (`AURC 0.3427 -> 0.3714`), whereas `trustdoc_lora_nli_linear` reaches `ECE = 0.0502` and `AURC = 0.3213`.

### C. Locked Held-Out FUNSD Test Significance (`N=898` RapidOCR)

| Method | ECE ↓ | Brier ↓ | NLL ↓ | AURC ↓ | AUROC ↑ | Risk@30% ↓ | Unsupp@50% ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `1_base_confidence` | 0.3326 | 0.3399 | 1.7285 | 0.4322 | 0.7915 | 0.3835 | 24.20% |
| `4_pipe_unfinetuned_nli` | **0.0275** | 0.1420 | 0.4218 | 0.4206 | 0.9050 | 0.3213 | 5.73% |
| **`6_structured_lora_nli_linear`** | 0.0329 | **0.1333** | **0.4004** | **0.4017** | 0.9084 | **0.2926** | 5.10% |
| `8_structured_lora_nli_ensemble` | 0.0336 | 0.1418 | 0.4281 | 0.4233 | **0.9396** | 0.3040 | **3.18%** |

- **Statistical Significance (`2,000`-resample paired bootstrap & McNemar)**: `6_structured_lora_nli_linear` improves Brier over both `4_pipe_unfinetuned_nli` (`p = 0.001`) and `1_base_confidence` (`p = 0.0`; McNemar `chi2_cc = 107.24, p = 2.13e-26`), while slashing valid-answer false NLI negative flags by **`44%` (`100 -> 56`)**.

### D. Split Conformal Risk Control & Zero-Shot OOD Transfer (`CORD-v2` & `DocVQA`)

- **CORD-v2 Zero-Shot OOD (`100` receipts, `520` queries: `338` ans / `182` natively unans; `78.02%` raw RapidOCR hallucination)**:
  - `8_structured_lora_nli_ensemble` cuts `AURC` (`0.3291 -> 0.2494`), boosts `AUROC` (`0.7196 -> 0.8231`), cuts `Risk@30%` (`0.3108 -> 0.1411`), and meets all conformal bounds (`alpha=0.01`: `94.44%` prec / `0.0000` uncond risk; `alpha=0.05`: `87.25%` prec / `0.0115` risk).
- **DocVQA Zero-Shot OOD (`200` docs, `308` queries: `200` ans / `108` swaps; `81.48%` raw RapidOCR hallucination)**:
  - `LoRA-Ensemble` holds `93.55%`–`100.0%` valid precision with `0.0000` hallucination risk at `alpha in {0.01, 0.03}` (`88.10%` prec / `0.0032` risk at `alpha=0.05`).
- **Observed Negative Results & Limitations**: Under severe open-genre shift (`FUNSD -> DocVQA`), FUNSD-adapted `LoRA-NLI` (`ECE = 0.2654`) is slightly less calibrated than unfinetuned `Pipe NLI` (`ECE = 0.2206`), and the conservative 5-member `Ensemble` collapses below the coverage floor for `>=50%` OOD targets (`ECE = 0.3924` on CORD / `0.3947` on DocVQA), illustrating a clear trade-off between conformal precision stability and unthresholded OOD probability sharpness.


## Phase 16 — Multi-Genre LoRA-NLI, Residual Deep Ensembles & Shift-Weighted Conformal Risk Control (`TRUSTDOC-LORA-NLI-MG-001`, `TRUSTDOC-MULTIGENRE-OOD-001`)

Configuration: [multigenre_lora_and_shift_conformal.yaml](file:///Users/bhanuprasadh/Desktop/KLU-M_Tech/1-2/DL-NLP/trustworthy_ai/configs/experiments/multigenre_lora_and_shift_conformal.yaml).

### A. Compute-Matched Multi-Genre LoRA-NLI Training (`TRUSTDOC-LORA-NLI-MG-001`)

- Prepared strictly zero-test-overlap training data: `100` disjoint **CORD-v2 validation** receipts (`543` QA queries: `353` ans / `190` unans) + `150` disjoint **DocVQA train** docs (`231` QA queries: `150` ans / `81` unans, all test IDs excluded) + `119` FUNSD train docs.
- Trained `cross-encoder/nli-deberta-v3-small` with identical rank-8 LoRA budget (**`149,763 / 142,044,675 = 0.1054%`** trainable params; `2,235` balanced pairs: FUNSD `1,020` + CORD `853` + DocVQA `362`; `383` internal dev pairs) for `620.1s` on CPU, reaching **`0.8258`** internal dev AUROC and merging into `artifacts/models/lora_nli_verifier_multigenre`.

### B. Elimination of Cross-Genre Calibration Drift (FUNSD Val Reliability Weights Frozen)

| Benchmark (`RapidOCR`) | Method | ECE ↓ | Brier ↓ | AURC ↓ | AUROC ↑ | Risk@30% ↓ | Valid False NLI ↓ |
|---|---|---:|---:|---:|---:|---:|---:|
| FUNSD Test (`N=898`) | `6_funsd_lora_nli_linear` | 0.0329 | **0.1333** | **0.4017** | 0.9084 | **0.2926** | 56 |
| FUNSD Test (`N=898`) | **`9_multigenre_lora_nli_linear`** | **0.0261** | 0.1372 | 0.4133 | 0.9166 | 0.3043 | **36** |
| FUNSD Test (`N=898`) | `10_multigenre_lora_nli_res_ens` | 0.0518 | 0.1441 | 0.4292 | **0.9381** | 0.3101 | **36** |
| CORD OOD (`N=520`) | `6_funsd_lora_nli_linear` | 0.1952 | 0.2528 | 0.2667 | 0.7848 | 0.1786 | 104 |
| CORD OOD (`N=520`) | `9_multigenre_lora_nli_linear` | **0.0548** | 0.1857 | 0.2525 | 0.8420 | 0.1242 | **45** |
| **CORD OOD (`N=520`)** | **`10_multigenre_lora_nli_res_ens`** | 0.0552 | **0.1632** | **0.2464** | **0.8695** | **0.1037** | **45** |
| DocVQA OOD (`N=308`) | `6_funsd_lora_nli_linear` | 0.2654 | 0.2898 | 0.3192 | 0.7853 | 0.2812 | 120 |
| DocVQA OOD (`N=308`) | `9_multigenre_lora_nli_linear` | 0.1499 | 0.2243 | **0.3033** | **0.8111** | **0.2043** | **65** |
| **DocVQA OOD (`N=308`)** | **`10_multigenre_lora_nli_res_ens`** | **0.0944** | **0.2111** | 0.3093 | 0.8094 | 0.2708 | **65** |

- **Bootstrap Significance (`2,000` resamples)**: Multi-Genre LoRA-NLI improves Brier significantly over Base across all 3 benchmarks (`p = 0.0` FUNSD & CORD, `p = 0.013` DocVQA), and significantly beats BOTH unfinetuned Pipe NLI (`p = 0.0`) and single-genre FUNSD-Only LoRA-NLI (`p = 0.0`) on CORD and DocVQA.
- **Residual Skip Ensemble Fix**: Adding the linear skip connection (`W_skip x + 0.5 tanh(MLP(x))`) and mild label smoothing (`0.03`) completely prevented the OOD logit collapse seen earlier (`ECE 0.3947 -> 0.0944` on DocVQA; `0.3924 -> 0.0552` on CORD).

### C. Standard vs. Covariate-Shift Weighted Split Conformal Risk Control (`alpha=0.05`)

- **DocVQA OOD Shift**: Standard Split CRC (`threshold=0.115 / 0.175`) violated the $\alpha=0.05$ risk target (`0.1266–0.1461` empirical hallucination). **Covariate-Shift Weighted Split CRC** (`WeightedConformalRiskController`, domain weights from unlabeled 14 verification signals only) raised thresholds (`0.630` linear / `0.580` ensemble), restoring strict empirical safety (**`0.0032` risk / `91.67%` precision** linear; **`0.0000` risk / `89.47%` precision** ensemble).
- **Honest Boundary on Moderate Receipt Shift (`CORD`, `alpha=0.05`)**: On CORD, the linear logistic domain classifier over the 14 verification signals assigned weights close to `1.0` (`threshold=0.115 / 0.175` unchanged -> `0.1154–0.1269` empirical risk at loose `alpha=0.05`), showing that visual/layout-embedding density ratios (beyond scalar verification features) are needed to adjust moderate shifts, while strict `alpha=0.01` Ensemble CRC still meets `< 0.01` safety (`0.0038` risk at `84.79%` precision).
