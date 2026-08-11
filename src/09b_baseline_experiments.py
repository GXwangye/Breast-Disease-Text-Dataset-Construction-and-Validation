# -*- coding: utf-8 -*-
"""
Step 9b: Baseline experiments on 8-class classification
Traditional ML (LR/SVM/RF/XGBoost) + Deep Learning (BERT/RoBERTa) + LLM (0-shot/few-shot)

Part of the breast disease text dataset construction pipeline.
Source data: Huatuo26M-Lite medical QA dataset.

Usage:
    python 09b_baseline_experiments.py [--data_dir DATA_DIR] [--output_dir OUTPUT_DIR]

Note: Update BASE_DIR below or pass --data_dir to specify your data directory.
"""

import os
import sys
import json
import time
import re
import jieba
import itertools
import warnings
warnings.filterwarnings('ignore')

# ==================== 基础库 ====================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

# ==================== 传统机器学习 ====================
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

# ==================== 深度学习 ====================
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AdamW

# ==================== 大语言模型（LLM） ====================
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock

# ==================== 配置 ====================
BASE_DIR = os.environ.get("BC_DATA_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(BASE_DIR, "experiment_data")
OUTPUT_DIR = os.path.join(BASE_DIR, "experiment_results", "baseline_8class")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 停用词文件
STOPWORD_FILE = os.path.join(BASE_DIR, "custom_stopwords.txt")

# 设备
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# LLM 配置
OLLAMA_ENDPOINTS = [
    "http://127.0.0.1:11434/api/generate",
    "http://127.0.0.1:11435/api/generate",
    "http://127.0.0.1:11436/api/generate",
    "http://127.0.0.1:11437/api/generate",
]
LLM_MODELS = {
    "glm4": "glm4:9b",
    "llama3": "llama3.1:latest",
    "deepseek": "deepseek-r1:8b"
}
MAX_WORKERS = 6
MAX_RETRIES = 3

print("=" * 70)
print("基线模型对比实验（8分类，A组数据）")
print("=" * 70)
print(f"设备: {DEVICE}")

# ==================== 1. 加载A组数据（已划分好的训练/测试集） ====================
print("\n[1] 加载A组数据集（8个乳腺细类）...")

train_path = os.path.join(DATA_DIR, 'A_train.csv')
test_path = os.path.join(DATA_DIR, 'A_test.csv')

if not os.path.exists(train_path) or not os.path.exists(test_path):
    raise FileNotFoundError(f"A_train.csv 或 A_test.csv 不存在，请先运行数据划分脚本")

train_df = pd.read_csv(train_path, encoding='utf-8-sig')
test_df = pd.read_csv(test_path, encoding='utf-8-sig')

X_train = train_df['text'].tolist()
y_train = train_df['label'].tolist()
X_test = test_df['text'].tolist()
y_test = test_df['label'].tolist()

# 获取所有标签
all_labels = sorted(set(y_train + y_test))
label2id = {l: i for i, l in enumerate(all_labels)}
id2label = {i: l for l, i in label2id.items()}
num_classes = len(all_labels)

print(f"   类别数: {num_classes}")
print(f"   类别: {all_labels}")
print(f"   训练集: {len(X_train)} 条")
print(f"   测试集: {len(X_test)} 条")

# 将标签转换为整数（用于传统ML和深度学习）
y_train_int = [label2id[l] for l in y_train]
y_test_int = [label2id[l] for l in y_test]

# ==================== 2. 加载停用词 ====================
def load_stopwords(filepath):
    stopwords = set()
    if os.path.exists(filepath):
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                w = line.strip()
                if w and not w.startswith('#'):
                    stopwords.add(w)
    stopwords.update(['，', '。', '！', '？', '、', '；', '：', ' ', '\t', '\n'])
    return stopwords

STOPWORDS = load_stopwords(STOPWORD_FILE)
print(f"\n加载停用词: {len(STOPWORDS)} 个")

def preprocess_text(text):
    if not text:
        return ""
    text = re.sub(r'\s+', ' ', text).strip()
    words = jieba.lcut(text)
    words = [w for w in words if w not in STOPWORDS and len(w) > 1]
    return ' '.join(words)

# 预处理文本（保留原始文本用于LLM，清洗后用于ML/DL）
X_train_clean = [preprocess_text(t) for t in X_train]
X_test_clean = [preprocess_text(t) for t in X_test]

# ==================== 存储所有结果 ====================
results = []

# ================================================================
# 3. 传统机器学习（4个模型）
# ================================================================
print("\n" + "=" * 70)
print("3. 传统机器学习模型")
print("=" * 70)

vectorizer = TfidfVectorizer(
    max_features=15000,
    min_df=2,
    max_df=0.8,
    ngram_range=(1, 2),
    sublinear_tf=True
)
X_train_tfidf = vectorizer.fit_transform(X_train_clean)
X_test_tfidf = vectorizer.transform(X_test_clean)
print(f"   TF-IDF特征维度: {X_train_tfidf.shape[1]}")

ml_models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42, multi_class='multinomial', solver='lbfgs'),
    "Linear SVM": LinearSVC(max_iter=2000, random_state=42, C=1.0),
    "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=20, random_state=42, n_jobs=-1),
    "XGBoost": XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, random_state=42, use_label_encoder=False, eval_metric='mlogloss')
}

for name, model in ml_models.items():
    print(f"\n   训练 {name}...")
    start = time.time()
    # 使用整数标签训练
    model.fit(X_train_tfidf, y_train_int)
    y_pred_int = model.predict(X_test_tfidf)
    # 将预测结果映射回字符串标签
    y_pred = [id2label[p] for p in y_pred_int]
    elapsed = time.time() - start
    
    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average='macro', zero_division=0)
    weighted_f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    
    results.append({
        'model': name,
        'type': 'Traditional ML',
        'accuracy': acc,
        'macro_f1': macro_f1,
        'weighted_f1': weighted_f1,
        'time': elapsed
    })
    print(f"      Accuracy: {acc:.4f}, Macro F1: {macro_f1:.4f}, 耗时: {elapsed:.1f}s")

# ================================================================
# 4. 深度学习（2个模型）
# ================================================================
print("\n" + "=" * 70)
print("4. 深度学习模型（微调）")
print("=" * 70)

class TextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=128):
        self.texts = texts
        # labels 应为整数列表
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len
    def __len__(self):
        return len(self.texts)
    def __getitem__(self, idx):
        enc = self.tokenizer.encode_plus(
            str(self.texts[idx]), truncation=True, padding='max_length',
            max_length=self.max_len, return_tensors='pt'
        )
        return {
            'input_ids': enc['input_ids'].flatten(),
            'attention_mask': enc['attention_mask'].flatten(),
            'labels': torch.tensor(self.labels[idx], dtype=torch.long)
        }

def train_bert_model(model_name, short_name, epochs=5, batch_size=32, lr=2e-5):
    print(f"\n   微调 {short_name}...")
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=num_classes)
    model.to(DEVICE)
    
    train_dataset = TextDataset(X_train_clean, y_train_int, tokenizer)
    test_dataset = TextDataset(X_test_clean, y_test_int, tokenizer)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    optimizer = AdamW(model.parameters(), lr=lr)
    
    start = time.time()
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for batch in train_loader:
            input_ids = batch['input_ids'].to(DEVICE)
            attention_mask = batch['attention_mask'].to(DEVICE)
            labels = batch['labels'].to(DEVICE)
            optimizer.zero_grad()
            outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"      Epoch {epoch+1}/{epochs}, Loss: {total_loss/len(train_loader):.4f}")
    
    # 评估
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch['input_ids'].to(DEVICE)
            attention_mask = batch['attention_mask'].to(DEVICE)
            labels = batch['labels'].to(DEVICE)
            outputs = model(input_ids, attention_mask=attention_mask)
            preds = torch.argmax(outputs.logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    y_pred_int = all_preds
    y_true_int = all_labels
    y_pred = [id2label[p] for p in y_pred_int]
    y_true = [id2label[l] for l in y_true_int]
    elapsed = time.time() - start
    
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    
    results.append({
        'model': short_name,
        'type': 'Deep Learning',
        'accuracy': acc,
        'macro_f1': macro_f1,
        'weighted_f1': weighted_f1,
        'time': elapsed
    })
    print(f"      Accuracy: {acc:.4f}, Macro F1: {macro_f1:.4f}, 耗时: {elapsed:.1f}s")
    
    del model
    torch.cuda.empty_cache()
    return y_pred, y_true

# 训练 BERT 和 RoBERTa
bert_models = [
    ("bert-base-chinese", "BERT-base-Chinese"),
    ("hfl/chinese-roberta-wwm-ext", "RoBERTa-wwm-ext")
]

for model_name, short_name in bert_models:
    try:
        train_bert_model(model_name, short_name)
    except Exception as e:
        print(f"      {short_name} 失败: {e}")

# ================================================================
# 5. 大语言模型（3个模型 × 2模式 = 6个实验）
# ================================================================
print("\n" + "=" * 70)
print("5. 大语言模型（8分类，0-shot + few-shot）")
print("=" * 70)

# 构建few-shot示例（从训练集中每类抽取1条）
def build_few_shot_examples(train_df, labels, random_seed=42):
    examples = []
    for label in labels:
        subset = train_df[train_df['label'] == label]
        if len(subset) == 0:
            continue
        sample = subset.sample(n=1, random_state=random_seed)
        text = sample.iloc[0]['text']
        # 精简文本
        if len(text) > 60:
            sentences = re.split(r'[。！？]', text)
            if sentences and len(sentences[0]) > 10:
                text = sentences[0] + "。"
            else:
                text = text[:60] + "…"
        examples.append((text, label))
    return examples

few_shot_examples = build_few_shot_examples(train_df, all_labels)
print(f"\n   构建 few-shot 示例（每类1条，共 {len(few_shot_examples)} 条）")

ZERO_SHOT_PROMPT = """你是医学文本分类专家。将患者问题归为以下8个类别之一，只输出类别名称。

类别：
1. 乳腺症状咨询 - 描述乳房硬块、疼痛、溢液等症状，问正不正常
2. 乳腺疾病诊断 - 已有检查报告或诊断，问是不是某病
3. 乳腺治疗方案 - 问怎么治疗、要不要手术、用什么药
4. 乳腺检查解读 - 问B超、钼靶、穿刺报告结果什么意思
5. 乳腺癌专项 - 明确提到乳腺癌，咨询治疗、复查、预后
6. 哺乳期管理 - 哺乳期奶水不足、通乳、乳腺炎、断奶
7. 乳腺术后随访 - 乳腺手术后复查、恢复、注意事项
8. 乳房外形/美容 - 隆胸、下垂、大小、发育咨询

患者问题：{text}
类别："""

FEW_SHOT_TEMPLATE = """你是医学文本分类专家。根据以下示例判断患者问题属于哪个类别。

示例：
{examples}

患者问题：{text}
类别："""

def build_few_shot_prompt(text, examples):
    example_str = "\n".join([f"问题：{ex[0]}\n类别：{ex[1]}" for ex in examples])
    return FEW_SHOT_TEMPLATE.format(examples=example_str, text=text)

# LLM调用函数
endpoint_cycle = itertools.cycle(OLLAMA_ENDPOINTS)
lock = Lock()
llm_stats = {name: {'total': 0, 'success': 0, 'failed': 0} for name in LLM_MODELS.keys()}

def call_llm(text, model_name, model_config, prompt_template, is_few_shot=False, examples=None):
    if is_few_shot and examples is not None:
        prompt = build_few_shot_prompt(text, examples)
    else:
        prompt = prompt_template.format(text=text[:300])
    
    url = next(endpoint_cycle)
    payload = {
        "model": model_config,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.0,
            "num_predict": 20,
            "top_p": 0.9
        }
    }
    if "deepseek" in model_name:
        payload["think"] = False
    if "llama3" in model_name:
        payload["options"]["stop"] = ["<|eot_id|>"]
    if "glm4" in model_name:
        payload["options"]["stop"] = ["<|im_end|>"]
    
    with lock:
        llm_stats[model_name]['total'] += 1
    
    for attempt in range(MAX_RETRIES):
        try:
            r = requests.post(url, json=payload, timeout=120)
            r.raise_for_status()
            content = r.json().get('response', '').strip()
            if not content:
                continue
            if "<think>" in content:
                content = re.sub(r'<think>.*?</think>', '', content, flags=re.DOTALL).strip()
            content = content.strip('"').strip("'").strip()
            
            for label in all_labels:
                if label in content:
                    with lock:
                        llm_stats[model_name]['success'] += 1
                    return label
            # 未匹配则重试
        except Exception as e:
            continue
        time.sleep(1)
    
    with lock:
        llm_stats[model_name]['failed'] += 1
    return "乳腺症状咨询"  # 默认，但标记失败

def evaluate_llm(model_name, model_config, mode_name, is_few_shot=False):
    print(f"\n   {model_name} ({mode_name})...")
    predictions = []
    start = time.time()
    
    examples = few_shot_examples if is_few_shot else None
    prompt = ZERO_SHOT_PROMPT if not is_few_shot else None
    
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [executor.submit(call_llm, text, model_name, model_config, 
                                  prompt, is_few_shot, examples) for text in X_test]
        for future in as_completed(futures):
            predictions.append(future.result())
    
    elapsed = time.time() - start
    acc = accuracy_score(y_test, predictions)
    macro_f1 = f1_score(y_test, predictions, average='macro', zero_division=0)
    weighted_f1 = f1_score(y_test, predictions, average='weighted', zero_division=0)
    
    results.append({
        'model': f"{model_name}-{mode_name}",
        'type': 'LLM',
        'accuracy': acc,
        'macro_f1': macro_f1,
        'weighted_f1': weighted_f1,
        'time': elapsed
    })
    print(f"      Accuracy: {acc:.4f}, Macro F1: {macro_f1:.4f}, 耗时: {elapsed:.1f}s")
    return predictions

for model_name, model_config in LLM_MODELS.items():
    evaluate_llm(model_name, model_config, "zero-shot", is_few_shot=False)
    evaluate_llm(model_name, model_config, "few-shot", is_few_shot=True)

# ================================================================
# 6. 结果汇总与可视化
# ================================================================
print("\n" + "=" * 70)
print("6. 结果汇总")
print("=" * 70)

df_results = pd.DataFrame(results)
df_results = df_results.sort_values('macro_f1', ascending=False)

print("\n各模型表现（按 Macro F1 排序）")
print("-" * 80)
print(df_results[['model', 'type', 'accuracy', 'macro_f1', 'weighted_f1', 'time']].to_string(index=False))

df_results.to_csv(os.path.join(OUTPUT_DIR, 'baseline_results_8class.csv'), index=False, encoding='utf-8-sig')

best_ml = df_results[df_results['type']=='Traditional ML'].iloc[0]['model']
best_dl = df_results[df_results['type']=='Deep Learning'].iloc[0]['model']
best_llm = df_results[df_results['type']=='LLM'].iloc[0]['model']

print(f"\n最佳模型: {best_ml} (ML), {best_dl} (DL), {best_llm} (LLM)")

# 可视化
fig, axes = plt.subplots(1, 2, figsize=(16, 8))

models_names = df_results['model'].tolist()
x = np.arange(len(models_names))
width = 0.25

axes[0].bar(x - width, df_results['accuracy'], width, label='Accuracy', color='#2E86AB')
axes[0].bar(x, df_results['macro_f1'], width, label='Macro F1', color='#A23B72')
axes[0].bar(x + width, df_results['weighted_f1'], width, label='Weighted F1', color='#F18F01')
axes[0].set_xlabel('Model')
axes[0].set_ylabel('Score')
axes[0].set_title('All Models Comparison (8-class)')
axes[0].set_xticks(x)
axes[0].set_xticklabels(models_names, rotation=45, ha='right', fontsize=8)
axes[0].legend()
axes[0].set_ylim(0, 1)
axes[0].grid(True, alpha=0.3)

type_avg = df_results.groupby('type')['macro_f1'].mean().sort_values(ascending=False)
type_colors = {'Traditional ML': '#2E86AB', 'Deep Learning': '#A23B72', 'LLM': '#F18F01'}
axes[1].bar(type_avg.index, type_avg.values, color=[type_colors.get(t, 'gray') for t in type_avg.index])
axes[1].set_xlabel('Model Type')
axes[1].set_ylabel('Average Macro F1')
axes[1].set_title('Average Macro F1 by Model Type')
axes[1].set_ylim(0, 1)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'baseline_comparison_8class.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(OUTPUT_DIR, 'baseline_comparison_8class.svg'), bbox_inches='tight')
plt.close()

print(f"\n? 可视化已保存至 {OUTPUT_DIR}")

# 保存分类报告（最佳传统ML）
def save_classification_report(model_name, y_true, y_pred, filename):
    report = classification_report(y_true, y_pred, output_dict=True)
    df_report = pd.DataFrame(report).transpose()
    df_report.to_csv(os.path.join(OUTPUT_DIR, filename), encoding='utf-8-sig')
    print(f"   分类报告已保存: {filename}")

best_ml_model = ml_models[best_ml]
best_ml_model.fit(X_train_tfidf, y_train_int)
y_pred_int = best_ml_model.predict(X_test_tfidf)
y_pred = [id2label[p] for p in y_pred_int]
save_classification_report(best_ml, y_test, y_pred, f'classification_report_{best_ml}.csv')

print("\n" + "=" * 70)
print("? 所有实验完成！")
print(f"?? 结果保存在: {OUTPUT_DIR}")
print("=" * 70)