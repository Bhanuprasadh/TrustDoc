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
