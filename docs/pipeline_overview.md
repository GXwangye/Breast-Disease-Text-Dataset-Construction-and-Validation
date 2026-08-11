# Pipeline Overview

## Architecture

```
Huatuo26M-Lite Raw Data (134MB, ~260K QA pairs)
        │
        ▼
[Step 1] Data Extraction
         Two-step keyword filtering:
         - Step 1: Core keywords (乳房/乳腺/乳头/乳晕/胸部/乳)
         - Step 2: Fine-grained keywords (91 terms: 51 disease + 32 treatment + 8 anatomy)
         Output: 7,152 breast-related samples + noise data
        │
        ▼
[Step 2] Tokenization
         jieba + medical dictionary + stopword filtering
         Output: Tokenized questions with indices
        │
        ▼
[Step 3] LDA Topic Modeling
         Grid search k=2-15, C_v coherence + perplexity
         Optimal: k=11, C_v=0.5345
         Output: Topic assignments, pyLDAvis visualization
        │
        ▼
[Step 4] Semantic Clustering
         ChineseBERT (simbert-base-chinese) embeddings
         → UMAP (n_components=8, cosine metric)
         → HDBSCAN (min_cluster_size=25)
         Output: Cluster assignments, quality metrics, TF-IDF keywords
        │
        ▼
[Step 5] LLM Scene Labeling (3 models in parallel)
         10 mutually exclusive scene labels:
         ├── GLM4:9b       (4-port polling, 8 threads)
         ├── Llama3.1       (4-port polling, 8 threads)
         └── DeepSeek-R1:8B (thinking disabled)
         Temperature=0.0 for deterministic output
        │
        ▼
[Step 6] Majority Voting
         - Three-model majority vote (ties → "ambiguous")
         - Cohen's Kappa pairwise agreement
         - Confidence scoring (1.0/0.67/0.33)
         Three-model full agreement: 56.5%
        │
        ▼
[Step 7] Human Review Sampling
         - 100% of fully-disagreed samples
         - 5% of partially-agreed samples
         Total reviewed: 781 samples (7.1%)
        │
        ▼
[Step 8] Dataset Split
         - Backfill human-corrected labels
         - Group A: 8 breast categories (80:20 stratified split)
         - Group B: non-breast + ambiguous (80:20 split)
         - Group C: noise (all retained)
         - 10-class → 5-class + noise = 6-class consolidation
        │
        ▼
[Step 9] Experiments
         9a. Cluster quality assessment (purity, overlap, mutual exclusivity)
         9b. Baseline (8-class):
             ├── Traditional ML: LR, Linear SVM, RF, XGBoost (TF-IDF)
             ├── Deep Learning: BERT-base-Chinese, RoBERTa-wwm-ext (fine-tuned)
             └── LLM: GLM4/Llama3/DeepSeek (0-shot + few-shot)
         9c. Validation (5 experiments):
             ├── Exp2: Noise robustness (A→A+C)
             ├── Exp3: Add negative samples (A+B→A+C)
             ├── Exp4: Full training (A+B+C→A+C)
             ├── Exp5: Internal generalization (A+B→A+B)
             └── Exp6: External generalization (A+B→medQA1/cMedQA2)
        │
        ▼
[Step 10] External Annotation
          10-class → 6-class label mapping for external datasets
          Human review backfill for external data
```

## Label Schema

### 10-Class (Initial)
| # | Label (CN) | Description |
|---|-----------|-------------|
| 1 | 乳腺症状咨询 | Breast symptom consultation |
| 2 | 乳腺疾病诊断 | Breast disease diagnosis |
| 3 | 乳腺治疗方案 | Breast treatment plan |
| 4 | 乳腺检查解读 | Breast examination interpretation |
| 5 | 乳腺癌专项 | Breast cancer specific |
| 6 | 哺乳期管理 | Lactation management |
| 7 | 乳腺术后随访 | Post-surgery follow-up |
| 8 | 乳房外形/美容 | Breast aesthetics |
| 9 | 非乳腺医疗问题 | Non-breast medical |
| 10 | 边界模糊 | Ambiguous |

### 6-Class (Consolidated)
| # | Label | Merged From |
|---|-------|-------------|
| 1 | 乳腺疾病症状咨询 | Labels 1-5 (symptom + diagnosis + treatment + examination + cancer) |
| 2 | 乳腺癌 | Label 5 (cancer-specific, separated) |
| 3 | 哺乳期管理 | Label 6 |
| 4 | 乳房美容 | Label 8 |
| 5 | 非乳腺医疗问题 | Labels 9 + 10 |
| 6 | 噪声 | Noise group C |

> **Note**: The 5-class schema excludes the noise group (C), resulting in 5 actual classification targets + 1 noise class for robustness testing.

## Key Parameters

| Parameter | Value | Location |
|-----------|-------|----------|
| Core keywords | 6 terms | `01_data_extraction.py` |
| Fine-grained keywords | 91 terms (51+32+8) | `configs/keywords.json` |
| LDA topic range | k=2-15 | `03_lda_topic_modeling.py` |
| Optimal k | 11 | Determined by C_v coherence |
| UMAP n_components | 8 | `04_semantic_clustering.py` |
| HDBSCAN min_cluster_size | 25 | `04_semantic_clustering.py` |
| LLM temperature | 0.0 | `05a/b/c_*.py` |
| Train/test split ratio | 80:20 | `08_dataset_split.py` |
| Random seed | 42 | All scripts |
| BERT max_length | 128 | `09b/c_*.py` |
| BERT learning rate | 2e-5 | `09b/c_*.py` |
| BERT epochs | 3-5 | `09b/c_*.py` |
