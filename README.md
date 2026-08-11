# Breast Disease Consultation Text Dataset — Construction & Validation

A curated Chinese breast-disease **consumer-health consultation text dataset**, built from the public, anonymized medical QA corpus **Huatuo-26M Lite** and labeled by **collaborative LLM annotation** (GLM-4, Llama-3, DeepSeek) with human-review calibration.

> Companion paper: *Construction and Validation of a Breast Disease Consultation Text Dataset via LLM Collaborative Annotation* — a **Data Descriptor** submitted to *Scientific Data* (Nature).  
> Permanent archive (with DOI): **Zenodo — *[DOI placeholder, assigned at deposition]*** → see [ZENODO_SYNC.md](./ZENODO_SYNC.md).

---

## Dataset at a glance

| Item | Value |
|---|---|
| Total QA pairs | 11,061 |
| Primary label schema | 5 classes (NBR / LAC / SYM / BC / COS) |
| Noise-robustness schema | 6 classes (5 + explicit *Noise group C*) |
| Original fine schema | 10 classes (transparency) |
| Three-LLM agreement | 56.5% unanimous; 781 samples (7.1%) human-reviewed |
| Best classifier | Linear SVM — 94.91% acc / 94.21% Macro-F1 (5-class) |
| External generalization | medQA1 72.11% / cMedQA2 69.32% Macro-F1 |

All texts are Chinese consumer-health QA **question** fields; **no personal health information (PHI)** is included.

## Label schemas

**5-class vocabulary (primary release)**

| Code | Class | Share (n=11,061) |
|---|---|---:|
| NBR | Non-Breast Medical Issues | 32.5% |
| LAC | Lactation Management | 30.3% |
| SYM | Symptom Consultation | 25.6% |
| BC | Breast Cancer | 6.9% |
| COS | Breast Cosmetics | 4.7% |

The **6-class schema** appends an explicit **Noise group C** (2,395 off-topic texts filtered out by the fine-grained lexicon) to the five substantive classes, for noise-robustness benchmarking (see paper, Experiments 2–4).

Full column dictionaries, file list, and the 10-class vocabulary are in **[DATA_README.md](./DATA_README.md)**.

## Repository structure

```
.
├── data/                     # public release CSVs (this is what Zenodo archives)
│   ├── breast_dataset_5class.csv
│   ├── breast_dataset_6class.csv
│   ├── breast_dataset_10class.csv
│   ├── A_train.csv  A_test.csv  B_train.csv  B_test.csv  C_all.csv
│   ├── medQA1_5class.csv  cMedQA2_5class.csv
│   ├── llm_votes.csv
│   └── human_review.csv
├── src/                      # 14 pipeline scripts (01–10)
├── configs/                  # keywords.json, custom_stopwords.txt, medical_terms_dict.txt
├── notebooks/                # exploratory notebook
├── docs/                     # pipeline_overview.md
├── build_release.py          # regenerates everything in data/ from BC_datasets/
├── DATA_README.md            # data dictionary
├── ZENODO_SYNC.md            # how to archive on Zenodo and obtain a DOI
├── LICENSE                   # MIT (code)
└── requirements.txt
```

## Quick start

```bash
# 1. (optional) regenerate the release CSVs from the raw pipeline outputs
#    set BC_DATA_DIR to your local BC_datasets/ path first
export BC_DATA_DIR=/path/to/BC_datasets
python build_release.py

# 2. install dependencies to re-run the construction pipeline
pip install -r requirements.txt   # Python 3.8+, Ollama with GLM-4/Llama-3/DeepSeek
```

## License

- **Data**: CC-BY 4.0
- **Code**: MIT

Redistribution and derivative use permitted with attribution. If the upstream Huatuo-26M Lite license imposes retained terms on secondary datasets, those terms are preserved.

## Citation

> Wang Y. (2026). *Construction and Validation of a Breast Disease Consultation Text Dataset via LLM Collaborative Annotation* [Data set]. Zenodo. https://doi.org/[DOI]

Please also cite the companion Data Descriptor and the Huatuo-26M Lite source corpus.
