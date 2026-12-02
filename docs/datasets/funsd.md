
# FUNSD Dataset Documentation

## Dataset Version

Original FUNSD 2019 dataset.

## Dataset Structure

- Training documents: 149
- Testing documents: 50
- Training semantic entities: 7,411
- Training words: 22,512
- Training unique ordered relations: 4,230

## Training Class Distribution

| Class | Count |
|---|---:|
| Header | 441 |
| Question | 3,266 |
| Answer | 2,802 |
| Other | 902 |

## Annotation Quality Assessment

- Documents inspected: 149
- Documents containing empty text entities: 69
- Empty text entities: 152
- Invalid bounding boxes detected: 0
- Invalid labels detected: 0
- Broken relationships detected: 0

## Preprocessing Policy

- Preserve original annotations.
- Retain empty text entities.
- Represent missing text explicitly using a binary feature.
- Preserve spatial information and entity relationships.
- Do not artificially generate missing text.
- Normalize spatial coordinates during feature extraction.

## Experimental Protocol

- Preserve the official test split.
- Derive validation documents exclusively from the official training split.
- Prevent document-level data leakage.
- Fit learned preprocessing transformations using training data only.
- Use macro F1 as the primary classification metric.

## Limitations

The annotation validator checks selected structural and geometric properties. It does not establish semantic annotation correctness.

The effect of empty text entities on classification performance remains experimentally unverified.

## Numerical Feature Preparation

- Training documents: 119
- Validation documents: 30
- Held-out test documents: 50
- Training entities: 5,894
- Validation entities: 1,517
- Numerical features: 20
- Random seed: 42
- Standardization: Z-score using training statistics
- Feature storage precision: float32
- Statistical verification precision: float64

## Numerical Integrity

All feature matrices contain finite values.
Training and validation document IDs are disjoint.
All four semantic classes are represented in both splits.
All 20 standardized training features have approximately
zero mean and unit standard deviation.

Numerical dataset integrity validation passed.

## Experimental Limitations

Ground-truth text and bounding boxes are used as inputs.
This experiment represents an oracle-input entity
classification baseline, not end-to-end document understanding.