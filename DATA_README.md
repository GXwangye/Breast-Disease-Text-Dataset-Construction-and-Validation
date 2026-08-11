# Breast Disease Consultation Text Dataset — Data Dictionary

**Dataset:** Construction and Validation of a Breast Disease Consultation Text Dataset via LLM Collaborative Annotation
**DOI:** *[Zenodo DOI — assigned at deposition]*
**GitHub:** https://github.com/GXwangye/Breast-Disease-Text-Dataset-Construction-and-Validation
**License:** CC-BY 4.0 (data) · MIT (code)

---

## 1. Overview

This repository releases the curated breast-disease consultation text dataset described in the accompanying Scientific Data Data Descriptor. The data originate from the public, anonymized medical QA corpus **Huatuo-26M Lite** (HuggingFace: `FreedomIntelligence/Huatuo26M-Lite`). All texts are Chinese consumer-health QA question fields; no personal health information (PHI) is included.

Two label schemas are released:

- **5-class schema (primary release):** the five substantive breast-related classes applied to the 11,061 curated QA pairs.
- **6-class schema:** the five substantive classes **plus an explicit Noise group (C)**, used for noise-robustness benchmarking (Experiments 2–4). Group C (2,395 off-topic texts filtered out by the fine-grained lexicon) is provided as negatives.

## 2. File list

| File | Description | Rows | Format |
|---|---|---:|---|
| `breast_dataset_5class.csv` | Primary release, refined 5-class labels | 11,061 | CSV / UTF-8 |
| `breast_dataset_6class.csv` | 5 classes + explicit Noise group C | 11,061 (+2,395 C) | CSV / UTF-8 |
| `breast_dataset_10class.csv` | Original 10-class labels (transparency) | 11,061 | CSV / UTF-8 |
| `A_train.csv` / `A_test.csv` | Breast-related split (8:2) | 5,976 / 1,494 | CSV / UTF-8 |
| `B_train.csv` / `B_test.csv` | Non-breast split (8:2) | 2,873 / 718 | CSV / UTF-8 |
| `C_all.csv` | Noisy negatives (keyword-matched, fine-lexicon-unmatched) | 2,395 | CSV / UTF-8 |
| `medQA1_5class.csv` | External dataset medQA1, 5-class mapped | 565 | CSV / UTF-8 |
| `cMedQA2_5class.csv` | External dataset cMedQA2, 5-class mapped | 3,728 | CSV / UTF-8 |
| `llm_votes.csv` | Per-sample three-LLM votes + confidence | 11,061 | CSV / UTF-8 |
| `human_review.csv` | Reviewed samples and corrections | 781 | CSV / UTF-8 |

## 3. Column dictionary

**`breast_dataset_5class.csv` / `breast_dataset_6class.csv` / `breast_dataset_10class.csv`**

| Column | Type | Description |
|---|---|---|
| `id` | string | Unique sample identifier (stable across schemas) |
| `text` | string | Original Chinese QA question text |
| `label` | string | Class label. 5-class: NBR/LAC/SYM/BC/COS; 6-class: +`Noise group C`; 10-class: original fine schema |
| `label_confidence` | float | Majority-vote fraction (1.0 = unanimous, 0.667 = two-of-three) |
| `source` | string | Provenance within Huatuo-26M Lite |

**`A_train.csv` / `A_test.csv` / `B_train.csv` / `B_test.csv` / `C_all.csv`**

| Column | Type | Description |
|---|---|---|
| `id` | string | Sample id |
| `text` | string | QA question text |
| `label` | string | Class label (breast / non-breast / noise) |

**`llm_votes.csv`**

| Column | Type | Description |
|---|---|---|
| `id` | string | Sample id |
| `glm4` | string | GLM4 assigned label |
| `llama3` | string | Llama3 assigned label |
| `deepseek` | string | DeepSeek assigned label |
| `vote_label` | string | Majority-vote label |
| `vote_confidence` | float | Majority-vote fraction |

**`human_review.csv`**

| Column | Type | Description |
|---|---|---|
| `id` | string | Sample id |
| `original_label` | string | Pre-review label |
| `corrected_label` | string | Human-corrected label |
| `review_type` | string | Full-disagreement / two-agreement |

**`medQA1_5class.csv` / `cMedQA2_5class.csv`**

| Column | Type | Description |
|---|---|---|
| `id` | string | Sample id |
| `text` | string | QA question text |
| `label` | string | 5-class mapped label |

## 4. Label schema

**5-class vocabulary**

| Code | Class | Share (n=11,061) |
|---|---|---:|
| NBR | Non-Breast Medical Issues | 32.5% (3,591) |
| LAC | Lactation Management | 30.3% (3,354) |
| SYM | Symptom Consultation | 25.6% (2,832) |
| BC | Breast Cancer | 6.9% (765) |
| COS | Breast Cosmetics | 4.7% (519) |

**6-class vocabulary:** the five classes above **+ Noise group C** (2,395 off-topic texts filtered by the fine-grained lexicon). The 6-class schema is provided for noise-robustness benchmarking and is not part of the primary 5-class release.

## 5. Encoding & format

- All CSV files are UTF-8 encoded, comma-delimited, with a header row.
- `text` fields are raw Chinese strings; no normalization beyond source extraction.

## 6. License & reuse

- Data released under **CC-BY 4.0**. Code released under **MIT**.
- Redistribution and derivative use permitted with attribution.
- If the upstream Huatuo-26M Lite license imposes retained terms on secondary datasets, those terms are preserved here.

## 7. Citation

> Wang Y. (2026). *Construction and Validation of a Breast Disease Consultation Text Dataset via LLM Collaborative Annotation* [Data set]. Zenodo. https://doi.org/[DOI]

Please also cite the accompanying Data Descriptor and the Huatuo-26M Lite source corpus.
