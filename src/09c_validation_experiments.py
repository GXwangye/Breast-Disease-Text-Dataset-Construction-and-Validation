# -*- coding: utf-8 -*-
"""
Step 9c: Progressive validation experiments (Exp2-6)
Noise robustness, negative sample addition, full training, internal/external generalization

Part of the breast disease text dataset construction pipeline.
Source data: Huatuo26M-Lite medical QA dataset.

Usage:
    python 09c_validation_experiments.py [--data_dir DATA_DIR] [--output_dir OUTPUT_DIR]

Note: Update BASE_DIR below or pass --data_dir to specify your data directory.
"""

import os
import sys
import re
import time
import pickle
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import jieba
import warnings
warnings.filterwarnings('ignore')

# ==================== 机器学习库 ====================
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report, confusion_matrix,
    roc_curve, roc_auc_score, auc
)
from sklearn.preprocessing import label_binarize

# ==================== 深度学习库 ====================
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AdamW

# ==================== 配置 ====================
BASE_DIR = os.environ.get("BC_DATA_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(BASE_DIR, "experiment_data")
EXTERNAL_DIR = os.path.join(BASE_DIR, "外部数据人工标注")
OUTPUT_DIR = os.path.join(BASE_DIR, "experiment_results", "validation_experiments")
MODEL_DIR = os.path.join(OUTPUT_DIR, "saved_models")
FIGURE_DIR = os.path.join(OUTPUT_DIR, "figures")
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(FIGURE_DIR, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("=" * 70)
print("验证实验（实验2-6）")
print("=" * 70)
print(f"设备: {DEVICE}")

# ==================== 停用词 ====================
STOPWORD_FILE = os.path.join(BASE_DIR, "custom_stopwords.txt")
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

def preprocess_text(text):
    if not text:
        return ""
    text = re.sub(r'\s+', ' ', text).strip()
    words = jieba.lcut(text)
    words = [w for w in words if w not in STOPWORDS and len(w) > 1]
    return ' '.join(words)

# ==================== 加载数据（自动检测标签列） ====================
def load_data(file_path, label_cols=['label', 'vote_label', 'final_label', 'new_label']):
    if not os.path.exists(file_path):
        return [], []
    df = pd.read_csv(file_path, encoding='utf-8-sig')
    label_col = None
    for col in label_cols:
        if col in df.columns:
            label_col = col
            break
    if label_col is None:
        raise ValueError(f"文件 {file_path} 无标签列，可用列: {df.columns.tolist()}")
    X = df['text'].apply(preprocess_text).tolist()
    y = df[label_col].tolist()
    return X, y

# ==================== 标签映射 ====================
LABELS_CN = ["乳腺疾病症状咨询", "乳腺癌", "哺乳期管理", "乳房美容", "非乳腺医疗问题"]
LABELS_EN = ["Breast Symptoms", "Breast Cancer", "Lactation Issues", "Breast Aesthetics", "Non-Breast Medical"]
LABEL_MAP = dict(zip(LABELS_CN, LABELS_EN))

# ==================== 1. 加载数据 ====================
print("\n[1] 加载数据...")
X_A_train, y_A_train = load_data(os.path.join(DATA_DIR, 'A_train_6class.csv'))
X_A_test, y_A_test = load_data(os.path.join(DATA_DIR, 'A_test_6class.csv'))
X_B_train, y_B_train = load_data(os.path.join(DATA_DIR, 'B_train_6class.csv'))
X_B_test, y_B_test = load_data(os.path.join(DATA_DIR, 'B_test_6class.csv'))

# C组（单独处理列名）
df_C = pd.read_csv(os.path.join(DATA_DIR, 'C_all_6class.csv'), encoding='utf-8-sig')
label_col_C = None
for col in ['label', 'vote_label', 'final_label', 'new_label']:
    if col in df_C.columns:
        label_col_C = col
        break
if label_col_C is None:
    raise ValueError(f"C_all_6class.csv 无标签列，可用列: {df_C.columns.tolist()}")
X_C = df_C['text'].apply(preprocess_text).tolist()
y_C = df_C[label_col_C].tolist()

# 外部数据
ext_data = {}
for name in ['medqa1', 'cmedqa2']:
    fpath = os.path.join(EXTERNAL_DIR, f'{name}_voting_results_6class.csv')
    if os.path.exists(fpath):
        df = pd.read_csv(fpath, encoding='utf-8-sig')
        label_col_ext = None
        for col in ['final_label', 'label', 'vote_label']:
            if col in df.columns:
                label_col_ext = col
                break
        if label_col_ext is not None:
            X = df['text'].apply(preprocess_text).tolist()
            y = df[label_col_ext].tolist()
            ext_data[name] = (X, y)
            print(f"   ? 加载外部 {name}: {len(X)} 条")
        else:
            print(f"   ?? {name} 无标签列，跳过")
    else:
        print(f"   ?? 外部文件不存在: {fpath}")

# ==================== 统一标签（从A、B、C构建） ====================
all_labels_combined = sorted(set(y_A_train + y_A_test + y_B_train + y_B_test + y_C))
label2id = {l: i for i, l in enumerate(all_labels_combined)}
id2label = {i: l for l, i in label2id.items()}
num_classes = len(all_labels_combined)
print(f"\n   总类别数: {num_classes}")
print(f"   类别: {all_labels_combined}")

y_A_train_int = [label2id[l] for l in y_A_train]
y_A_test_int = [label2id[l] for l in y_A_test]
y_B_train_int = [label2id[l] for l in y_B_train]
y_B_test_int = [label2id[l] for l in y_B_test]
y_C_int = [label2id[l] for l in y_C]

print(f"\n   A_train: {len(X_A_train)} 条")
print(f"   A_test: {len(X_A_test)} 条")
print(f"   B_train: {len(X_B_train)} 条")
print(f"   B_test: {len(X_B_test)} 条")
print(f"   C: {len(X_C)} 条")
print(f"   外部: {list(ext_data.keys())}")

# ==================== 2. 定义实验 ====================
experiments = [
    {
        'name': 'Exp2_Noise',
        'label': '实验2: 抗噪',
        'X_train': X_A_train, 'y_train': y_A_train, 'y_train_int': y_A_train_int,
        'X_test': X_A_test + X_C, 'y_test': y_A_test + y_C,
        'y_test_int': y_A_test_int + y_C_int
    },
    {
        'name': 'Exp3_Negative',
        'label': '实验3: +负样本',
        'X_train': X_A_train + X_B_train,
        'y_train': y_A_train + y_B_train,
        'y_train_int': y_A_train_int + y_B_train_int,
        'X_test': X_A_test + X_C,
        'y_test': y_A_test + y_C,
        'y_test_int': y_A_test_int + y_C_int
    },
    {
        'name': 'Exp4_Full',
        'label': '实验4: 全量',
        'X_train': X_A_train + X_B_train + X_C,
        'y_train': y_A_train + y_B_train + y_C,
        'y_train_int': y_A_train_int + y_B_train_int + y_C_int,
        'X_test': X_A_test + X_C,
        'y_test': y_A_test + y_C,
        'y_test_int': y_A_test_int + y_C_int
    },
    {
        'name': 'Exp5_Internal_Generalization',
        'label': '实验5: 内部泛化',
        'X_train': X_A_train + X_B_train,
        'y_train': y_A_train + y_B_train,
        'y_train_int': y_A_train_int + y_B_train_int,
        'X_test': X_A_test + X_B_test,
        'y_test': y_A_test + y_B_test,
        'y_test_int': y_A_test_int + y_B_test_int
    }
]

# ==================== 3. 定义模型 ====================
class BertClassifier:
    def __init__(self, model_name, num_labels, device, epochs=3, batch_size=32, lr=2e-5):
        self.model_name = model_name
        self.num_labels = num_labels
        self.device = device
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.model = None
        self.tokenizer = None

    def fit(self, X_train, y_train):
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name, num_labels=self.num_labels
        ).to(self.device)

        dataset = self._create_dataset(X_train, y_train)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        optimizer = AdamW(self.model.parameters(), lr=self.lr)

        for epoch in range(self.epochs):
            self.model.train()
            total_loss = 0
            for batch in loader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                optimizer.zero_grad()
                outputs = self.model(input_ids, attention_mask=attention_mask, labels=labels)
                loss = outputs.loss
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            print(f"      Epoch {epoch+1}/{self.epochs}, Loss: {total_loss/len(loader):.4f}")

    def predict(self, X_test):
        self.model.eval()
        dataset = self._create_dataset(X_test, [0]*len(X_test), train=False)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False)
        preds = []
        with torch.no_grad():
            for batch in loader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                outputs = self.model(input_ids, attention_mask=attention_mask)
                pred = torch.argmax(outputs.logits, dim=1)
                preds.extend(pred.cpu().numpy())
        return [id2label[p] for p in preds]  # 返回字符串标签

    def predict_proba(self, X_test):
        self.model.eval()
        dataset = self._create_dataset(X_test, [0]*len(X_test), train=False)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False)
        probas = []
        with torch.no_grad():
            for batch in loader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                outputs = self.model(input_ids, attention_mask=attention_mask)
                proba = torch.softmax(outputs.logits, dim=1)
                probas.extend(proba.cpu().numpy())
        return np.array(probas)

    def _create_dataset(self, texts, labels, train=True):
        class SimpleDataset(Dataset):
            def __init__(self, texts, labels, tokenizer, max_len=128):
                self.texts = texts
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
        return SimpleDataset(texts, labels, self.tokenizer)

    def save(self, path):
        os.makedirs(path, exist_ok=True)
        self.model.save_pretrained(os.path.join(path, 'model'))
        self.tokenizer.save_pretrained(os.path.join(path, 'tokenizer'))
        with open(os.path.join(path, 'config.json'), 'w') as f:
            json.dump({'num_labels': self.num_labels, 'model_name': self.model_name}, f)

    def load(self, path):
        self.tokenizer = AutoTokenizer.from_pretrained(os.path.join(path, 'tokenizer'))
        self.model = AutoModelForSequenceClassification.from_pretrained(
            os.path.join(path, 'model'), num_labels=self.num_labels
        ).to(self.device)

# ==================== 4. 初始化模型（移除 XGBoost） ====================
print("\n[3] 初始化模型...")

ml_models = {
    "Linear SVM": LinearSVC(max_iter=2000, random_state=42, C=1.0),
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42, multi_class='multinomial', solver='lbfgs')
}

dl_models = {
    "RoBERTa": BertClassifier('hfl/chinese-roberta-wwm-ext', num_classes, DEVICE, epochs=3),
    "BERT": BertClassifier('bert-base-chinese', num_classes, DEVICE, epochs=3)
}

all_models = {**ml_models, **dl_models}
print(f"   共 {len(all_models)} 个模型")

# ==================== 5. 运行实验 ====================
print("\n[4] 运行实验...")

results = []
vectorizer = None

for exp in experiments:
    print(f"\n   {exp['label']}")
    exp_results = {'experiment': exp['label'], 'experiment_id': exp['name']}

    for model_name, model in all_models.items():
        print(f"      {model_name}...")
        start = time.time()

        if model_name in ['Linear SVM', 'Logistic Regression']:
            # 传统ML使用TF-IDF + 整数标签
            if vectorizer is None:
                vectorizer = TfidfVectorizer(max_features=15000, min_df=2, max_df=0.8,
                                             ngram_range=(1, 2), sublinear_tf=True)
                vectorizer.fit(exp['X_train'])
            X_train_tfidf = vectorizer.transform(exp['X_train'])
            X_test_tfidf = vectorizer.transform(exp['X_test'])
            # 训练使用整数标签
            model.fit(X_train_tfidf, exp['y_train_int'])
            # 预测得到整数
            y_pred_int = model.predict(X_test_tfidf)
            # 映射为字符串以便评估
            y_pred = [id2label[p] for p in y_pred_int]
            # 保存实验5的模型
            if exp['name'] == 'Exp5_Internal_Generalization':
                model_path = os.path.join(MODEL_DIR, f"{model_name}_{exp['name']}.pkl")
                with open(model_path, 'wb') as f:
                    pickle.dump({'model': model, 'vectorizer': vectorizer}, f)
        else:
            # 深度学习直接使用整数标签（内部已处理）
            model.fit(exp['X_train'], exp['y_train_int'])
            y_pred = model.predict(exp['X_test'])  # 返回字符串标签

        elapsed = time.time() - start
        acc = accuracy_score(exp['y_test'], y_pred)  # y_test 是字符串
        macro_f1 = f1_score(exp['y_test'], y_pred, average='macro', zero_division=0)
        weighted_f1 = f1_score(exp['y_test'], y_pred, average='weighted', zero_division=0)

        exp_results[model_name] = {'accuracy': acc, 'macro_f1': macro_f1, 'weighted_f1': weighted_f1, 'time': elapsed}
        print(f"         Acc: {acc:.4f}, Macro F1: {macro_f1:.4f}, 耗时: {elapsed:.1f}s")

    results.append(exp_results)

# ==================== 6. 外部泛化（实验6） ====================
print("\n[5] 实验6: 外部泛化（A_train + B_train → medQA1, cMedQA2）")

if ext_data:
    ext_results = []
    # 只使用传统ML模型进行外部验证
    for model_name, model in ml_models.items():
        print(f"   训练 {model_name}...")
        if vectorizer is None:
            vectorizer = TfidfVectorizer(max_features=15000, min_df=2, max_df=0.8,
                                         ngram_range=(1, 2), sublinear_tf=True)
            vectorizer.fit(X_A_train + X_B_train)
        X_train_tfidf = vectorizer.transform(X_A_train + X_B_train)
        model.fit(X_train_tfidf, y_A_train_int + y_B_train_int)

        for ext_name, (X_ext, y_ext) in ext_data.items():
            X_ext_tfidf = vectorizer.transform(X_ext)
            y_pred_int = model.predict(X_ext_tfidf)
            y_pred = [id2label[p] for p in y_pred_int]
            acc = accuracy_score(y_ext, y_pred)
            macro_f1 = f1_score(y_ext, y_pred, average='macro', zero_division=0)
            weighted_f1 = f1_score(y_ext, y_pred, average='weighted', zero_division=0)
            ext_results.append({
                'Dataset': ext_name,
                'Model': model_name,
                'Accuracy': acc,
                'Macro F1': macro_f1,
                'Weighted F1': weighted_f1
            })
            print(f"      {model_name} on {ext_name}: Acc={acc:.4f}, Macro F1={macro_f1:.4f}")

    if ext_results:
        df_ext = pd.DataFrame(ext_results)
        df_ext.to_csv(os.path.join(OUTPUT_DIR, 'external_validation_exp6.csv'), index=False, encoding='utf-8-sig')
        print(f"   ? 外部验证: {os.path.join(OUTPUT_DIR, 'external_validation_exp6.csv')}")
else:
    print("   ?? 无外部数据，跳过实验6")

# ==================== 7. 结果汇总 ====================
print("\n[6] 生成结果汇总...")

summary_data = []
for exp in results:
    for model_name, metrics in exp.items():
        if model_name == 'experiment' or model_name == 'experiment_id':
            continue
        summary_data.append({
            'Experiment': exp['experiment'],
            'Model': model_name,
            'Accuracy': metrics['accuracy'],
            'Macro F1': metrics['macro_f1'],
            'Weighted F1': metrics['weighted_f1'],
            'Time (s)': metrics['time']
        })

df_summary = pd.DataFrame(summary_data)
df_summary = df_summary.sort_values(['Experiment', 'Macro F1'], ascending=[True, False])
df_summary.to_csv(os.path.join(OUTPUT_DIR, 'experiment_summary.csv'), index=False, encoding='utf-8-sig')
print(f"   ? 汇总表: {os.path.join(OUTPUT_DIR, 'experiment_summary.csv')}")

# ==================== 8. 生成图表 ====================
print("\n[7] 生成SCI图表...")

# 8.1 性能汇总柱状图
fig, ax = plt.subplots(figsize=(14, 7))
experiments = df_summary['Experiment'].unique()
models = df_summary['Model'].unique()
x = np.arange(len(models))
width = 0.18
colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#3B1F2B', '#1A7F64']

for i, exp in enumerate(experiments):
    sub = df_summary[df_summary['Experiment'] == exp]
    vals = [sub[sub['Model'] == m]['Macro F1'].values[0] if m in sub['Model'].values else 0 for m in models]
    ax.bar(x + i*width, vals, width, label=exp, color=colors[i % len(colors)])

ax.set_xlabel('Model', fontweight='bold')
ax.set_ylabel('Macro F1 Score', fontweight='bold')
ax.set_title('Validation Experiments: Macro F1 Comparison', fontweight='bold')
ax.set_xticks(x + width * (len(experiments)-1) / 2)
ax.set_xticklabels(models, rotation=45, ha='right')
ax.set_ylim(0, 1.05)
ax.legend(loc='lower right', fontsize=8)
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(FIGURE_DIR, 'macro_f1_comparison.svg'), format='svg')
plt.close()
print(f"   ? Macro F1对比图: {os.path.join(FIGURE_DIR, 'macro_f1_comparison.svg')}")

# 8.2 性能提升趋势图
fig, ax = plt.subplots(figsize=(10, 6))
exp_order = ['实验2: 抗噪', '实验3: +负样本', '实验4: 全量', '实验5: 内部泛化']
for model in models:
    vals = []
    for exp in exp_order:
        val = df_summary[(df_summary['Experiment'] == exp) & (df_summary['Model'] == model)]['Macro F1'].values
        vals.append(val[0] if len(val) > 0 else 0)
    ax.plot(exp_order, vals, marker='o', linewidth=2, label=model)

ax.set_xlabel('Experiment', fontweight='bold')
ax.set_ylabel('Macro F1 Score', fontweight='bold')
ax.set_title('Performance Trend Across Experiments', fontweight='bold')
ax.set_ylim(0, 1.05)
ax.legend(loc='lower right')
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(FIGURE_DIR, 'performance_trend.svg'), format='svg')
plt.close()
print(f"   ? 性能趋势图: {os.path.join(FIGURE_DIR, 'performance_trend.svg')}")

# 8.3 外部验证结果
if ext_results:
    df_ext_plot = pd.DataFrame(ext_results)
    fig, ax = plt.subplots(figsize=(10, 6))
    datasets = df_ext_plot['Dataset'].unique()
    models_ext = df_ext_plot['Model'].unique()
    x = np.arange(len(datasets))
    width = 0.2
    for i, model in enumerate(models_ext):
        sub = df_ext_plot[df_ext_plot['Model'] == model]
        vals = [sub[sub['Dataset'] == d]['Macro F1'].values[0] for d in datasets]
        ax.bar(x + i*width, vals, width, label=model, color=colors[i % len(colors)])
    ax.set_xlabel('External Dataset', fontweight='bold')
    ax.set_ylabel('Macro F1 Score', fontweight='bold')
    ax.set_title('Experiment 6: External Generalization', fontweight='bold')
    ax.set_xticks(x + width * (len(models_ext)-1) / 2)
    ax.set_xticklabels(datasets)
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURE_DIR, 'external_validation.svg'), format='svg')
    plt.close()
    print(f"   ? 外部验证图: {os.path.join(FIGURE_DIR, 'external_validation.svg')}")

print("\n" + "=" * 70)
print("? 全部完成!")
print(f"?? 结果: {OUTPUT_DIR}")
print(f"?? 图表: {FIGURE_DIR}")
print(f"?? 模型: {MODEL_DIR}")
print("=" * 70)