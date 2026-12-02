# Experimental Evaluation Protocol

## Reproducibility

- Record dataset versions and checksums.
- Record model versions and configurations.
- Use fixed and documented random seeds.
- Record dependency versions and Git commit hashes.
- Preserve experimental logs and predictions.

## Dataset Management

- Preserve official dataset splits where available.
- Prevent document-level data leakage.
- Use validation data for hyperparameter selection and calibration.
- Reserve test data for final evaluation.
- Document dataset licenses and limitations.

## Baseline Comparison

- Majority-class baseline for classification.
- Traditional machine learning baseline.
- Artificial neural network baseline.
- Text-only document question answering.
- Layout-aware document understanding.
- Multimodal document understanding.

## Ablation Studies

Compare the proposed system with configurations excluding:

- Visual features.
- Spatial features.
- Evidence verification.
- Uncertainty calibration.
- Selective answering.

## Reporting

Report task performance, reliability, computational efficiency, uncertainty estimates and failure cases.

Do not fabricate, selectively omit or manipulate experimental results.