# Held-Out FUNSD Test Qualitative & Quantitative Error Analysis (`FUNSD-FINAL-TEST-001`)

**Scope:** Post-evaluation diagnostic analysis over the **50 official FUNSD held-out test documents** (`2,332` labeled entities, `2,270` non-empty entities, `898` QA queries: `584` answerable + `314` cross-document unanswerable), computed directly from [error_analysis_summary.json](file:///Users/bhanuprasadh/Desktop/KLU-M_Tech/1-2/DL-NLP/trustworthy_ai/artifacts/experiments/FUNSD-FINAL-TEST-001/error_analysis_summary.json) without modifying or re-tuning any model or threshold.

---

## 1. Entity Classification Error Modes (`2,332` Test Entities)

| Model | Test Errors | High-Conf Errors (`>= 0.8`) | Dominant Confusion Pairs |
|---|---:|---:|---|
| `distilbert_oracle` | 542 | 255 | `answer -> other` (`170`), `question -> other` (`100`), `answer -> question` (`73`), `header -> question` (`48`) |
| `layoutlmv3_oracle` | 325 | 199 | `question -> answer` (`81`), `question -> other` (`64`), `other -> answer` (`53`), `header -> question` (`35`) |
| `layoutlmv3_rapidocr` | 480 | 223 | `question -> answer` (`151`), `question -> other` (`93`), `other -> answer` (`52`), `answer -> other` (`47`) |

### Key Diagnostic Observations
1. **Why 2D Layout Eliminates Paragraph-to-Answer Confusion**: Text-only `DistilBERT` misclassifies `170` ground-truth `answer` spans as `other` (e.g., `82092117` entity `24` at `0.9953` confidence, `83553333_3334` entity `50` at `0.9945` confidence) because short codes, dates, and person names are lexically indistinguishable from boilerplate prose without spatial key-value alignment.
2. **Residual Role Ambiguity in `LayoutLMv3`**: Even with multimodal spatial layout (`86.06%` accuracy), `LayoutLMv3` makes `199` errors with raw confidence `>= 0.8` (`82253058_3059` entity `16`: `other -> header` at `0.9970`; `87528380` entities `87, 88`: `question -> answer` at `0.9961, 0.9956`), typically involving bolded section prompts or standalone table values lacking explicit colons.
3. **OCR Error Cascade Amplifies `question -> answer` Confusion (`81 -> 151`)**: Under `RapidOCR`, broken bounding boxes and missed punctuation (e.g., dropped colons on `"87332450"` entities `27, 28, 6`) cause `question -> answer` misclassifications to nearly double (`81 -> 151`). Validation-fitted Temperature Scaling (`T = 1.3339`) cuts raw high-confidence `>= 0.9` entity errors on `LayoutLMv3 + RapidOCR` by **50%** (`146 -> 73`).

---

## 2. RapidOCR Failures on Scanned Test Documents

Across all 50 held-out test documents (`1.12 s/page` mean CPU runtime), `RapidOCR` achieves **`95.07%`** entity detection recall (`2,157 / 2,270`) and **`0.7668`** mean entity text similarity (ANLS), yet only **`34.45%`** exact match while still reporting **`0.9400`** mean OCR line confidence.

- **Worst Test Pages** ([per_document_ocr_eval_test.csv](file:///Users/bhanuprasadh/Desktop/KLU-M_Tech/1-2/DL-NLP/trustworthy_ai/artifacts/experiments/FUNSD-FINAL-TEST-001/per_document_ocr_eval_test.csv)):
  - `87428306`: Entity recall `0.7576` (`25/33`), text similarity `0.5169`, exact match `9.09%`, despite `0.9224` mean OCR confidence (`low_conf_ratio = 0.0303`).
  - `87594142_87594144`: Entity recall `0.7183` (`51/71`), text similarity `0.5207`, exact match `18.31%`, despite `0.9312` OCR confidence (`mean_best_iou = 0.3880`, dense multi-block table layout).
  - `87086073`: `0.5768` text similarity, low contrast (`contrast_std = 39.16`, `low_conf_ratio = 0.1111`).
  - `87137840`: `13.89%` exact match (`mean_ocr_confidence = 0.8598`, `low_conf_ratio = 0.1429`, character substitutions such as `"TESTARTICLE RECELPT"`).
- **Best Test Pages**: Clean low-density forms such as `82491256` (`1.000` recall, `0.9485` ANLS, `73.68%` exact match, `0.000` low-conf ratio) and `85629964` (`1.000` recall, `0.9421` ANLS, `0.8088` best IoU).

---

## 3. Selective QA & Hallucination Verification (`898` RapidOCR Queries)

Using the frozen validation-fitted estimator (`artifacts/models/trustdoc_reliability_rapidocr.joblib`) on completely unseen held-out test QA predictions (`layoutlm_docqa` full-page RapidOCR):

- **Baseline Hallucination Behavior**: Raw `LayoutLM-DocQA` predicts spurious spans on **`55.41%`** (`174/314`) of unanswerable RapidOCR queries (`62.42%` on Oracle) and **`49.68%`** even when thresholding raw confidence `>= 0.5`.
- **TrustDoc 3-Way Policy Outcome (`tau_low = 0.35, tau_high = 0.65`)**:
  - `ANSWER` (`182` queries, `20.27%`): **`74.18%`** valid answer precision; only **`1/182` (`0.55%`)** unanswerable leak.
  - `REVIEW` (`207` queries, `23.05%`): **`50.24%`** valid precision, `4.83%` unanswerable fraction.
  - `ABSTAIN` (`509` queries, `56.68%`): `11.20%` valid precision, **`59.53%`** unanswerable concentration.

### Representative Case Studies (Observed Test Records)

1. **High-Confidence Unanswerable Hallucinations Caught (`123` cases with raw confidence `>= 0.6`)**:
   - `82250337_0338_unans_24` (*"What is the Steel tips?"*): Raw QA predicted `"FULLS"` with **`0.999996`** confidence -> TrustDoc scored **`0.2057`** (`ABSTAIN`), triggered by `weak_question_grounding` (`token_cov = 0.0`) and `weak_nli_evidence_support` (`margin = -0.077`).
   - `87137840_unans_115` (*"What is the Paper?"*): Raw QA predicted `"TESTARTICLE RECELPT"` at **`0.999972`** confidence -> TrustDoc scored **`0.0257`** (`ABSTAIN`), catching `weak_question_grounding = 0.0`, `poor_spatial_proximity = 0.1726`, and `nli_support_margin = -0.9898`.
   - `92380595_unans_308` (*"What is the Name of Account?"*): Raw QA predicted `"033052"` at **`0.999966`** confidence -> TrustDoc scored **`0.0708`** (`ABSTAIN`, `nli_margin = -0.9989`, `proximity = 0.1521`).

2. **Verified High-Precision Answers (`109` answerable cases with `ANLS >= 0.8` in `ANSWER` bucket)**:
   - `83823750_q_26` (*"What is the Sender Voice Number?"*): Predicted `"212-450-4785"` (`ANLS = 0.857`, reliability **`0.9175`**, `ANSWER`, `question_token_cov = 1.0`, `proximity = 0.9103`, `nli_margin = +0.1164`).
   - `82253058_3059_q_4` (*"What is the DATE?"*): Predicted `"12/10/96"` (`ANLS = 0.800`, reliability **`0.8859`**, `ANSWER`, `nli_margin = +0.9225`, `proximity = 0.8550`).

3. **Single Missed Unanswerable Leak (`1 / 314` in `ANSWER` bucket)**:
   - `83772145_unans_266` (*"What is the Pages (Including cover page)?"*): Raw QA predicted `"3"` (`0.9998` conf), and TrustDoc assigned **`0.7120`** (`ANSWER`) because document `83772145` legitimately contains a generic page-count line matching `pages`/`cover` (`question_token_cov = 0.75`, `nli_margin = +0.9580`). *Limitation*: Lexical swap filters based solely on normalized question-label string matching miss semantically equivalent form headers already present in the target page.

4. **False Abstentions on Correct Answerable Queries (`42` cases with `ANLS >= 0.8` assigned to `ABSTAIN`)**:
   - **Short/ambiguous anchor collisions (`poor_spatial_proximity`, `weak_question_grounding`)**: On `89856243_q_2` (*"What is the Date?"*, `ANLS = 0.9375`) and `86328049_8050_q_12` (*"What is the Name?"*, `ANLS = 0.9167`), repeated or OCR-fragmented short keys caused anchor grounding to miss or lock onto a distant field (`proximity = 0.0474` and `0.1832`), depressing reliability (`0.0540` and `0.0868`).
   - **Format-sensitive NLI negatives on numeric/fax strings (`weak_nli_evidence_support`)**: On `86328049_8050_q_38` (*"What is the FAX NOv?"* -> `"917-663-5593"`, `ANLS = 0.857`) and `82092117_q_4` (*"What is the Fax?"* -> `"614-466-5087"`, `ANLS = 0.857`), flat `"|"`-delimited OCR snippets without visual table structure led `nli-deberta-v3-small` to output negative support margins (`-0.340` and `-0.969`).
   - **Aggregate reason frequencies across `REVIEW + ABSTAIN` (`716` queries)**: `weak_nli_evidence_support` (`471`), `poor_spatial_proximity` (`369`), `weak_question_grounding` (`299`), `weak_answer_region_match` (`179`), `empty_model_output` (`165`), `degraded_ocr_quality` (`7`).

5. **Coverage Ceiling Observation (`>= 70%` Demand)**:
   - Because `314 / 898 = 34.97%` of queries are genuinely unanswerable, maximum noise-free answerable coverage is capped at `65.03%`. Demanding `>= 70%` or `>= 80%` coverage mathematically forces a detector with `0.905–0.986` AUROC to admit abstained unanswerable queries, explaining why selective methods dominate base confidence across the feasible `<= 65%` regime (`Risk@30%: 0.3256 -> 0.1673` Oracle; `Risk@50%: 0.4442 -> 0.4071` RapidOCR).
