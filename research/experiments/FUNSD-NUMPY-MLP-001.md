
# Experiment: FUNSD-NUMPY-MLP-001

## 1. Objective

Establish a lightweight neural network baseline for semantic
entity classification and investigate preliminary prediction
reliability using the FUNSD dataset.

## 2. Dataset

- Dataset: Original FUNSD 2019
- Training documents: 119
- Validation documents: 30
- Held-out test documents: 50
- Training entities: 5894
- Validation entities: 1517
- Input features: 20
- Split seed: 42
- Standardization: Training-only Z-score normalization

## 3. Model Architecture

- Implementation: Pure NumPy
- Architecture: 20 -> 64 -> 32 -> 4
- Hidden activation: ReLU
- Output activation: Softmax
- Hidden initialization: He normal
- Output initialization: Xavier normal
- Trainable parameters: 3556
- Parameter precision: float32
- Loss: Unweighted cross-entropy
- Optimizer: Mini-batch SGD
- Learning rate: 0.01
- Batch size: 64
- Epochs: 100
- Random seed: 42
- Checkpoint selection: Validation macro F1

## 4. Implementation Verification

- Unit tests: 93 passed
- Ruff checks: Passed
- Manual backpropagation: Verified
- Numerical gradient verification: All six tensors passed
- Gradient checking precision: float64
- Maximum observed relative gradient error: 1.124075e-10
- Gradient verification threshold: 1e-6

## 5. Classification Results

| Metric | Majority baseline | NumPy MLP |
|---|---:|---:|
| Validation accuracy | 0.456163 | 0.720501 |
| Validation macro F1 | 0.156632 | 0.622311 |

Additional MLP results:

- Validation loss: 0.732385
- Macro precision: 0.720275
- Macro recall: 0.586308
- Weighted F1: 0.708610
- Best epoch: 92
- Optimizer updates: 9300
- Training runtime: 1.0124 seconds
- Device: Apple Silicon CPU

Runtime includes training and epoch-level evaluation.

## 6. Per-Class Performance

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Header | 0.7174 | 0.3113 | 0.4342 | 106 |
| Question | 0.7457 | 0.8092 | 0.7762 | 692 |
| Answer | 0.6876 | 0.7939 | 0.7369 | 524 |
| Other | 0.7304 | 0.4308 | 0.5419 | 195 |

## 7. Confusion Matrix

Class order: Header, Question, Answer, Other.

Rows represent actual classes.
Columns represent predicted classes.

| Actual / Predicted | Header | Question | Answer | Other |
|---|---:|---:|---:|---:|
| Header | 33 | 61 | 11 | 1 |
| Question | 7 | 560 | 114 | 11 |
| Answer | 2 | 87 | 416 | 19 |
| Other | 4 | 43 | 64 | 84 |

## 8. Reliability Results

- Expected calibration error: 0.02931551
- ECE binning: 10 equal-width bins
- Multiclass Brier score: 0.40670411
- Mean confidence: 0.70549525
- Observed accuracy: 0.72050099
- Correct predictions: 1093
- Incorrect predictions: 424
- Predictions with confidence >= 0.9: 250
- Incorrect predictions with confidence >= 0.9: 25
- Mean confidence of correct predictions: 0.7376466
- Mean confidence of incorrect predictions: 0.6226145

## 9. Selective Prediction Results

| Threshold | Coverage | Selective Risk | Accepted |
|---:|---:|---:|---:|
| 0.00 | 1.000000 | 0.279499 | 1517 |
| 0.50 | 0.853659 | 0.248649 | 1295 |
| 0.70 | 0.514832 | 0.160051 | 781 |
| 0.80 | 0.365194 | 0.124549 | 554 |
| 0.90 | 0.164799 | 0.100000 | 250 |
| 0.95 | 0.058668 | 0.044944 | 89 |

## 10. Observations

1. The NumPy MLP outperformed the majority-class baseline.
2. Question and Answer achieved the strongest F1 scores.
3. Header and Other exhibited relatively low recall.
4. Question-Answer confusion accounted for 201 of 424 errors.
5. High-confidence incorrect predictions were observed.
6. Confidence-based abstention reduced selective risk at
   the reported thresholds while reducing coverage.
7. Training and validation loss curves suggest emerging
   overfitting.

## 11. Limitations

- Ground-truth text and bounding boxes are used.
- Features are handcrafted rather than learned multimodal
  representations.
- Only one random seed and one validation split are evaluated.
- Validation data is also used for checkpoint selection.
- No independent calibration dataset is used.
- No statistical significance or confidence intervals are reported.
- Runtime is a single measurement, not a benchmark distribution.
- Official test data has not been evaluated.
- The experiment concerns entity classification, not document QA.
- No state-of-the-art or research novelty claim is established.

## 12. Future Experiments

- Equivalent PyTorch MLP
- Logistic regression and other classical baselines
- Class-weighted cross-entropy
- Text-only and spatial-only feature ablations
- Learned semantic representations
- Layout-aware document models
- Multiple-seed experiments
- Independent uncertainty calibration
- Risk-coverage comparison at matched coverage

## 13. Reproducibility

Configuration:
configs/experiments/numpy_mlp_baseline.yaml

Artifacts:
artifacts/experiments/FUNSD-NUMPY-MLP-001/

Execution:

    uv run python scripts/14_train_numpy_mlp.py
    uv run python scripts/15_evaluate_numpy_mlp.py
    uv run python scripts/16_analyze_reliability.py

Status: Completed exploratory validation experiment.
