# -*- coding: utf-8 -*-
"""
Step 8: Human label backfill and dataset splitting
Backfills reviewed labels, splits into A(breast)/B(non-breast)/C(noise) groups (80:20)

Part of the breast disease text dataset construction pipeline.
Source data: Huatuo26M-Lite medical QA dataset.

Usage:
    python 08_dataset_split.py [--data_dir DATA_DIR] [--output_dir OUTPUT_DIR]

Note: Update BASE_DIR below or pass --data_dir to specify your data directory.
"""

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import shutil
import warnings
warnings.filterwarnings('ignore')

BASE_DIR = os.environ.get("BC_DATA_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ==================== 输入文件 ====================
FINAL_LABELS = os.path.join(BASE_DIR, "voting_results", "final_labels.csv")
HUMAN_REVIEW = os.path.join(BASE_DIR, "human_review_samples", "human_review_samples.csv")
NOISE_FILE = os.path.join(BASE_DIR, "乳腺粗语料提取结果", "noise_questions_only.txt")

# ==================== 输出目录 ====================
OUTPUT_DIR = os.path.join(BASE_DIR, "experiment_data")
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 70)
print("人工标签回填 + 实验数据集重新生成")
print("=" * 70)

# ==================== 1. 定义分组标签 ====================
A_LABELS = [
    "乳腺症状咨询",
    "乳腺疾病诊断",
    "乳腺治疗方案",
    "乳腺检查解读",
    "乳腺癌专项",
    "哺乳期管理",
    "乳腺术后随访",
    "乳房外形/美容"
]

B_LABELS = [
    "非乳腺医疗问题",
    "边界模糊"
]

# 所有有效标签
ALL_VALID_LABELS = A_LABELS + B_LABELS

# ==================== 2. 读取数据 ====================
print("\n[1] 读取数据...")

# 2.1 读取 final_labels.csv
df_final = pd.read_csv(FINAL_LABELS, encoding='utf-8-sig')
print(f"   final_labels.csv: {len(df_final)} 条")

# 备份
backup_path = os.path.join(BASE_DIR, "voting_results", "final_labels_backup.csv")
df_final.to_csv(backup_path, index=False, encoding='utf-8-sig')
print(f"   已备份: {backup_path}")

# 2.2 读取人工审核文件
try:
    df_human = pd.read_csv(HUMAN_REVIEW, encoding='utf-8-sig')
    print(f"   人工审核文件: {len(df_human)} 条")
except FileNotFoundError:
    # 尝试Excel格式
    df_human = pd.read_excel(HUMAN_REVIEW.replace('.csv', '.xlsx'))
    print(f"   人工审核文件(Excel): {len(df_human)} 条")

# 查看人工审核文件的列
print(f"   列名: {df_human.columns.tolist()}")

# ==================== 3. 识别人工审核结果列 ====================
print("\n[2] 识别人工审核结果列...")

human_col = None
for col in df_human.columns:
    if '人工审核结果' in col or '人工标签' in col or 'corrected' in col.lower():
        human_col = col
        break

if human_col is None:
    # 尝试模糊匹配
    for col in df_human.columns:
        if '审核' in col or '标签' in col or '结果' in col:
            human_col = col
            break

if human_col is None:
    print(f"   ? 未找到人工审核结果列")
    print(f"   现有列: {df_human.columns.tolist()}")
    exit()

print(f"   使用列: {human_col}")

# 检查是否有索引列
index_col = None
for col in ['index', '序号', 'ID', 'id']:
    if col in df_human.columns:
        index_col = col
        break

if index_col is None:
    print(f"   ? 未找到索引列")
    exit()

print(f"   使用索引列: {index_col}")

# ==================== 4. 筛选已审核的样本 ====================
print("\n[3] 筛选已审核样本...")

# 筛选人工审核结果不为空的样本
df_human_valid = df_human[df_human[human_col].notna() & (df_human[human_col] != "")].copy()
print(f"   已审核样本: {len(df_human_valid)} 条")

if len(df_human_valid) == 0:
    print("   ?? 没有已审核的样本，无需回填")
else:
    # 统计人工审核结果的分布
    print("\n   人工审核标签分布:")
    for label, count in df_human_valid[human_col].value_counts().items():
        print(f"      {label}: {count} 条")
    
    # 检查是否有无效标签
    invalid_labels = df_human_valid[~df_human_valid[human_col].isin(ALL_VALID_LABELS)]
    if len(invalid_labels) > 0:
        print(f"\n   ?? 发现 {len(invalid_labels)} 个无效标签:")
        for _, row in invalid_labels.head(10).iterrows():
            print(f"      索引 {row[index_col]}: {row[human_col]}")

# ==================== 5. 回填人工标签 ====================
print("\n[4] 回填人工标签...")

corrected_count = 0
not_found_count = 0
invalid_count = 0

for _, row in df_human_valid.iterrows():
    idx = row[index_col]
    label = row[human_col]
    
    # 检查标签是否有效
    if label not in ALL_VALID_LABELS:
        invalid_count += 1
        continue
    
    # 检查索引是否存在
    if idx in df_final['index'].values:
        df_final.loc[df_final['index'] == idx, 'vote_label'] = label
        corrected_count += 1
    else:
        not_found_count += 1

print(f"   已回填: {corrected_count} 条")
print(f"   索引未找到: {not_found_count} 条")
print(f"   无效标签: {invalid_count} 条")

# ==================== 6. 保存更新后的最终标签 ====================
print("\n[5] 保存更新后的最终标签...")

updated_path = os.path.join(BASE_DIR, "voting_results", "final_labels_corrected.csv")
df_final.to_csv(updated_path, index=False, encoding='utf-8-sig')
print(f"   ? 更新后文件: {updated_path}")

# 替换原文件
shutil.copy(updated_path, FINAL_LABELS)
print(f"   ? 已覆盖原文件: {FINAL_LABELS}")

# ==================== 7. 重新划分数据集 ====================
print("\n[6] 重新划分数据集...")

# 7.1 分割 A 和 B
df_A = df_final[df_final['vote_label'].isin(A_LABELS)].copy()
df_B = df_final[df_final['vote_label'].isin(B_LABELS)].copy()

print(f"   A组（乳腺相关）: {len(df_A)} 条")
print(f"   B组（非乳腺）: {len(df_B)} 条")

# 7.2 读取C组噪声
if os.path.exists(NOISE_FILE):
    with open(NOISE_FILE, 'r', encoding='utf-8') as f:
        noise_lines = [line.strip() for line in f if line.strip()]
    noise_texts = []
    noise_indices = []
    for line in noise_lines:
        parts = line.split('\t', maxsplit=1)
        if len(parts) == 2 and parts[0].isdigit():
            noise_indices.append(int(parts[0]))
            noise_texts.append(parts[1].strip())
        else:
            noise_indices.append(len(noise_indices) + 1)
            noise_texts.append(line)
    df_C = pd.DataFrame({
        'index': noise_indices,
        'text': noise_texts,
        'vote_label': '噪声'
    })
    print(f"   C组（噪声）: {len(df_C)} 条")
else:
    df_C = pd.DataFrame()
    print(f"   ?? 噪声文件不存在")

# 7.3 A组8:2划分
X_A = df_A['text']
y_A = df_A['vote_label']
X_A_train, X_A_test, y_A_train, y_A_test = train_test_split(
    X_A, y_A,
    test_size=0.2,
    random_state=42,
    stratify=y_A
)
print(f"\n   A_train: {len(X_A_train)} 条")
print(f"   A_test: {len(X_A_test)} 条")

# 7.4 B组划分
if len(df_B) > 1:
    X_B = df_B['text']
    y_B = df_B['vote_label']
    X_B_train, X_B_test, y_B_train, y_B_test = train_test_split(
        X_B, y_B,
        test_size=0.2,
        random_state=42,
        stratify=y_B
    )
    print(f"   B_train: {len(X_B_train)} 条")
    print(f"   B_test: {len(X_B_test)} 条")
else:
    X_B_train, y_B_train = X_B, y_B
    X_B_test, y_B_test = pd.Series([]), pd.Series([])

# ==================== 8. 保存所有数据集 ====================
print("\n[7] 保存所有数据集...")

# 8.1 A组
pd.DataFrame({'text': X_A_train, 'label': y_A_train}).to_csv(
    os.path.join(OUTPUT_DIR, 'A_train.csv'), index=False, encoding='utf-8-sig'
)
pd.DataFrame({'text': X_A_test, 'label': y_A_test}).to_csv(
    os.path.join(OUTPUT_DIR, 'A_test.csv'), index=False, encoding='utf-8-sig'
)
print(f"   ? A_train.csv: {len(X_A_train)} 条")
print(f"   ? A_test.csv: {len(X_A_test)} 条")

# 8.2 B组
pd.DataFrame({'text': X_B_train, 'label': y_B_train}).to_csv(
    os.path.join(OUTPUT_DIR, 'B_train.csv'), index=False, encoding='utf-8-sig'
)
if len(X_B_test) > 0:
    pd.DataFrame({'text': X_B_test, 'label': y_B_test}).to_csv(
        os.path.join(OUTPUT_DIR, 'B_test.csv'), index=False, encoding='utf-8-sig'
    )
df_B.to_csv(os.path.join(OUTPUT_DIR, 'B_all.csv'), index=False, encoding='utf-8-sig')
print(f"   ? B组文件已保存")

# 8.3 C组
if not df_C.empty:
    df_C.to_csv(os.path.join(OUTPUT_DIR, 'C_all.csv'), index=False, encoding='utf-8-sig')
    print(f"   ? C_all.csv: {len(df_C)} 条")

# 8.4 A组全部
df_A.to_csv(os.path.join(OUTPUT_DIR, 'A_all.csv'), index=False, encoding='utf-8-sig')
print(f"   ? A_all.csv: {len(df_A)} 条")

# 8.5 AB_train（A+B组合）
df_AB_train = pd.concat([
    pd.DataFrame({'text': X_A_train, 'label': y_A_train}),
    pd.DataFrame({'text': X_B_train, 'label': y_B_train})
], ignore_index=True)
df_AB_train.to_csv(os.path.join(OUTPUT_DIR, 'AB_train.csv'), index=False, encoding='utf-8-sig')
print(f"   ? AB_train.csv: {len(df_AB_train)} 条")

# 8.6 10分类数据集
df_all = pd.concat([
    df_A[['text', 'vote_label']].rename(columns={'vote_label': 'label'}),
    df_B[['text', 'vote_label']].rename(columns={'vote_label': 'label'})
], ignore_index=True)

if not df_C.empty:
    df_all = pd.concat([
        df_all,
        df_C[['text', 'vote_label']].rename(columns={'vote_label': 'label'})
    ], ignore_index=True)

X_all = df_all['text']
y_all = df_all['label']
X_all_train, X_all_test, y_all_train, y_all_test = train_test_split(
    X_all, y_all,
    test_size=0.2,
    random_state=42,
    stratify=y_all
)
pd.DataFrame({'text': X_all_train, 'label': y_all_train}).to_csv(
    os.path.join(OUTPUT_DIR, 'train_10class.csv'), index=False, encoding='utf-8-sig'
)
pd.DataFrame({'text': X_all_test, 'label': y_all_test}).to_csv(
    os.path.join(OUTPUT_DIR, 'test_10class.csv'), index=False, encoding='utf-8-sig'
)
print(f"   ? train_10class.csv: {len(X_all_train)} 条")
print(f"   ? test_10class.csv: {len(X_all_test)} 条")

# ==================== 9. 统计汇总 ====================
print("\n" + "=" * 70)
print("数据统计汇总")
print("=" * 70)

print(f"\n回填统计:")
print(f"   已回填: {corrected_count} 条")
print(f"   索引未找到: {not_found_count} 条")
print(f"   无效标签: {invalid_count} 条")

print(f"\nA组标签分布:")
for label in A_LABELS:
    count = len(df_A[df_A['vote_label'] == label])
    if count > 0:
        print(f"   {label}: {count} 条 ({count/len(df_A)*100:.1f}%)")

print(f"\nB组标签分布:")
for label in B_LABELS:
    count = len(df_B[df_B['vote_label'] == label])
    if count > 0:
        print(f"   {label}: {count} 条 ({count/len(df_B)*100:.1f}%)")

print(f"""
┌─────────────────────────────────────────────────────────────┐
│  人工标签回填 + 数据集重新划分完成                              │
├─────────────────────────────────────────────────────────────┤
│  回填人工标签: {corrected_count} 条                                   │
│  更新后标签: {updated_path}                            │
│                                                             │
│  A组（正样本，8类）: {len(df_A):>6} 条                              │
│    ├── A_train（80%）: {len(X_A_train):>6} 条                    │
│    └── A_test（20%）: {len(X_A_test):>6} 条                     │
│                                                             │
│  B组（负样本）: {len(df_B):>6} 条                                  │
│  C组（噪声）: {len(df_C):>6} 条                                   │
│                                                             │
│  输出目录: {OUTPUT_DIR}                                       │
└─────────────────────────────────────────────────────────────┘
""")

print("=" * 70)
print("? 完成!")