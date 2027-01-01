# Research Gap Analysis

**Status:** Literature-grounded research gap established (`2027-01-01`, based on systematic review of `P001`–`P014`). Experimental validation pending.

## 1. Established Findings from Existing Literature

1. **Multimodal Layout Matters, OCR Propagates Errors** (`LayoutLM`, `LayoutLMv3`, `Donut`): Combining text and 2D spatial layout significantly outperforms text-only encoders on noisy forms (`FUNSD`), while OCR-free generative models avoid OCR failure cascades at the cost of hallucination and weaker spatial grounding.
2. **Calibration Alone Does Not Fix Selective Ranking** (`Guo et al., 2017`; `Kamath et al., 2020`): Temperature scaling reduces `ECE`/`NLL` without altering prediction ranking (`AURC`); selective QA under domain shift requires a separate error-prediction calibrator over informative signals.
3. **Frontier Scale & Prompting Fail on Abstention** (`AbstentionBench`, NeurIPS 2025; `VRD-UQA`, AAAI 2026): Larger models and reasoning fine-tuning fail—or even worsen by 24%—on unanswerable and layout-corrupted document queries.
4. **Right Answer, Wrong Reason in DocRAG & DocVQA** (`MMDocRAG`, NeurIPS 2025; `DocScope`, NeurIPS 2026; `DocAttriBench`, BMVC 2026; `M3Grounder`, CVPR 2026): Even strong MLLMs ground answers poorly (`Complete@Correct <= 29–38.3%`), and fine-grained grounders do not model uncertainty, calibration, or abstention.

## 2. Locked Research Gap

Existing document AI literature treats **evidence grounding/attribution**, **unanswerability/abstention**, **probability calibration**, and **resource efficiency** in isolation—with recent grounding and abstention benchmarks relying predominantly on heavy cloud-scale MLLMs/VLMs.

Specifically, there is a lack of **lightweight, resource-constrained document intelligence systems** that jointly fuse:
- **Evidence relevance** (retrieval/grounding alignment between query and candidate regions),
- **Evidence sufficiency & consistency** (entailment/verification that retrieved regions actually support the candidate answer),
- **Document & OCR quality signals** (image degradation, OCR confidence, layout integrity), and
- **Base predictive uncertainty** (entropy, margin, calibrated probabilities)

into a **calibrated multi-signal reliability estimator** driving a 3-way selective policy (`ANSWER`, `REVIEW`, `ABSTAIN`) evaluated at matched coverage.

## 3. Proposed TrustDoc Contribution

1. **Multi-Signal Evidence-Aware Reliability Estimator**: A lightweight calibrated meta-estimator combining base predictive uncertainty, retrieved evidence relevance/sufficiency, NLI answer-evidence consistency, and document/OCR quality indicators.
2. **Three-Way Selective Answering Policy (`ANSWER / REVIEW / ABSTAIN`)**: Separating high-confidence verified answers from ambiguous/partially supported cases (`REVIEW`) and unsupported/corrupted queries (`ABSTAIN`).
3. **Matched-Coverage & Degradation Robustness Evaluation**: Benchmarking Risk-Coverage (`AURC`), `ECE`, `Brier`, Unsupported Answer Rate, and Unanswerability Detection under OCR errors, synthetic scan degradations, and entity/layout-perturbed unanswerable queries.
4. **Apple-Silicon Resource-Efficient Architecture**: Comparing compact layout/text encoders and parameter-efficient (`LoRA`) or distilled verifiers against uncalibrated baselines with explicit latency, memory, and parameter budgets.

## 4. Required Experimental Comparisons

- Uncalibrated base model confidence (softmax max-prob / entropy).
- Post-hoc Temperature Scaling (fit on dedicated calibration fold).
- Evidence-verification-only filtering.
- Learned confidence calibrator without document-quality/evidence features (`Kamath et al.` style).
- **Proposed TrustDoc Multi-Signal Reliability Estimator** (with controlled ablations removing each signal group).
