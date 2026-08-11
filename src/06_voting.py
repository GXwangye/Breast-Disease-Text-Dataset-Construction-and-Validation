# -*- coding: utf-8 -*-
"""
Step 6: Three-model majority voting and consistency analysis
Merges GLM4/Llama3/DeepSeek labels, computes Cohen's Kappa, exports disagreement samples

Part of the breast disease text dataset construction pipeline.
Source data: Huatuo26M-Lite medical QA dataset.

Usage:
    python 06_voting.py [--data_dir DATA_DIR] [--output_dir OUTPUT_DIR]

Note: Update BASE_DIR below or pass --data_dir to specify your data directory.
"""

import os
import pandas as pd
import numpy as np
from collections import Counter
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import cohen_kappa_score
from itertools import combinations
import re

# ==================== 配置 ====================
BASE_DIR = os.environ.get("BC_DATA_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

MODEL_CONFIG = {
    "glm4": {
        "dir": os.path.join(BASE_DIR, "scene_classification"),
        "file": "scene_labels_glm4_norule.csv",   # 如果不存在请改成 scene_labels_glm4.csv
        "label_col": "scene",
        "text_col": "text"
    },
    "llama3": {
        "dir": os.path.join(BASE_DIR, "llama3_scene_classification"),
        "file": "scene_labels_llama3.csv",
        "label_col": "scene",
        "text_col": "text"
    },
    "deepseek": {
        "dir": os.path.join(BASE_DIR, "deepseek_scene_classification"),
        "file": "scene_labels_deepseek.csv",
        "label_col": "scene",
        "text_col": "text"
    }
}

OUTPUT_DIR = os.path.join(BASE_DIR, "voting_results")
os.makedirs(OUTPUT_DIR, exist_ok=True)

SCENE_LABELS = [
    "乳腺症状咨询",
    "乳腺疾病诊断",
    "乳腺治疗方案",
    "乳腺检查解读",
    "乳腺癌专项",
    "哺乳期管理",
    "乳腺术后随访",
    "乳房外形/美容",
    "非乳腺医疗问题",
    "边界模糊"
]

print("=" * 70)
print("三模型标注投票与一致性分析")
print("=" * 70)

# ==================== 1. 读取三个模型结果（包含 text 列） ====================
print("\n[1] 读取模型标注结果...")

df_dict = {}
models = list(MODEL_CONFIG.keys())
common_columns = ['index', 'text']  # 需要保留的列

for name, config in MODEL_CONFIG.items():
    file_path = os.path.join(config["dir"], config["file"])
    if os.path.exists(file_path):
        df = pd.read_csv(file_path, encoding='utf-8-sig')
        # 确定场景列名
        scene_col = config["label_col"]
        if scene_col not in df.columns:
            for col in df.columns:
                if 'scene' in col.lower() or 'label' in col.lower():
                    scene_col = col
                    break
        # 确定文本列名
        text_col = config.get("text_col", "text")
        if text_col not in df.columns:
            for col in df.columns:
                if 'text' in col.lower() or '问题' in col:
                    text_col = col
                    break
        # 保留需要的列
        cols_to_keep = ['index', text_col, scene_col]
        df_sub = df[cols_to_keep].rename(columns={scene_col: f'scene_{name}', text_col: 'text'})
        df_dict[name] = df_sub
        print(f"   ? {name}: {len(df_sub)} 条")
    else:
        print(f"   ? {name}: 文件不存在: {file_path}")

# 合并：确保所有模型都有相同的 index
df_merge = None
for name, df in df_dict.items():
    if df_merge is None:
        df_merge = df
    else:
        df_merge = df_merge.merge(df, on=['index', 'text'], how='inner')

print(f"\n   合并后: {len(df_merge)} 条")

# 如果数据为空则退出
if len(df_merge) == 0:
    print("? 没有可用的数据，请检查文件路径和列名")
    exit()

# ==================== 2. 一致性统计 ====================
print("\n[2] 一致性分析...")

# 2.1 整体一致率
all_same_mask = True
for i in range(len(models)):
    for j in range(i+1, len(models)):
        all_same_mask = all_same_mask & (df_merge[f'scene_{models[i]}'] == df_merge[f'scene_{models[j]}'])
all_same_count = all_same_mask.sum()
print(f"\n   三模型完全一致: {all_same_count} 条 ({all_same_count/len(df_merge)*100:.1f}%)")

# 2.2 两两一致率
print(f"\n   两两一致性:")
for i, j in combinations(models, 2):
    same = (df_merge[f'scene_{i}'] == df_merge[f'scene_{j}']).sum()
    pct = same / len(df_merge) * 100
    print(f"      {i} vs {j}: {same} 条 ({pct:.1f}%)")

# 2.3 Cohen's Kappa
print(f"\n   Cohen's Kappa (两两):")
for i, j in combinations(models, 2):
    try:
        kappa = cohen_kappa_score(df_merge[f'scene_{i}'], df_merge[f'scene_{j}'])
        print(f"      {i} vs {j}: {kappa:.4f}")
    except Exception as e:
        print(f"      {i} vs {j}: 计算失败 ({e})")

# 2.4 各模型标签分布
print(f"\n   各模型标签分布 (%):")
for name in models:
    dist = df_merge[f'scene_{name}'].value_counts(normalize=True) * 100
    print(f"   {name}:")
    for label, pct in dist.items():
        print(f"      {label}: {pct:.1f}%")

# ==================== 3. 多数投票 ====================
print("\n[3] 多数投票...")

def majority_vote(row):
    votes = [row[f'scene_{m}'] for m in models]
    counter = Counter(votes)
    most_common = counter.most_common()
    if len(most_common) >= 2 and most_common[0][1] == most_common[1][1]:
        return "边界模糊"
    return most_common[0][0]

def confidence_score(row):
    votes = [row[f'scene_{m}'] for m in models]
    counter = Counter(votes)
    max_count = counter.most_common(1)[0][1]
    return max_count / len(votes)

df_merge['vote_label'] = df_merge.apply(majority_vote, axis=1)
df_merge['vote_confidence'] = df_merge.apply(confidence_score, axis=1)

# 投票结果统计
vote_dist = df_merge['vote_label'].value_counts()
print(f"\n   投票结果分布:")
for label, count in vote_dist.items():
    pct = count / len(df_merge) * 100
    print(f"      {label}: {count} 条 ({pct:.1f}%)")

high_conf = (df_merge['vote_confidence'] == 1.0).sum()
low_conf = (df_merge['vote_confidence'] < 1.0).sum()
print(f"\n   置信度:")
print(f"      高置信度 (三票一致): {high_conf} 条 ({high_conf/len(df_merge)*100:.1f}%)")
print(f"      低置信度 (有分歧): {low_conf} 条 ({low_conf/len(df_merge)*100:.1f}%)")

# ==================== 4. 分歧样本分析 ====================
print("\n[4] 分歧样本分析...")

disagreement_mask = (df_merge[f'scene_{models[0]}'] != df_merge[f'scene_{models[1]}']) | \
                    (df_merge[f'scene_{models[1]}'] != df_merge[f'scene_{models[2]}'])
df_disagreement = df_merge[disagreement_mask].copy()

if len(df_disagreement) > 0:
    def get_vote_detail(row):
        return f"{row[f'scene_{models[0]}']} / {row[f'scene_{models[1]}']} / {row[f'scene_{models[2]}']}"
    df_disagreement['vote_detail'] = df_disagreement.apply(get_vote_detail, axis=1)
    vote_detail_dist = df_disagreement['vote_detail'].value_counts()
    print(f"\n   分歧样本数: {len(df_disagreement)} 条 ({len(df_disagreement)/len(df_merge)*100:.1f}%)")
    print(f"\n   分歧组合 Top 10:")
    for detail, count in vote_detail_dist.head(10).items():
        print(f"      {detail}: {count} 条")

# ==================== 5. 保存结果 ====================
print("\n[5] 保存结果...")

# 5.1 完整投票结果
df_merge.to_csv(os.path.join(OUTPUT_DIR, 'voting_results.csv'), index=False, encoding='utf-8-sig')
print(f"   ? 投票结果: voting_results.csv")

# 5.2 分歧样本
if len(df_disagreement) > 0:
    df_disagreement.to_csv(os.path.join(OUTPUT_DIR, 'disagreement_samples.csv'), index=False, encoding='utf-8-sig')
    print(f"   ? 分歧样本: disagreement_samples.csv")

# 5.3 最终标签（含问题和投票结果）
df_final = df_merge[['index', 'text', 'vote_label', 'vote_confidence']].copy()
df_final.to_csv(os.path.join(OUTPUT_DIR, 'final_labels.csv'), index=False, encoding='utf-8-sig')
print(f"   ? 最终标签: final_labels.csv")

# 5.4 乳腺正样本
breast_labels = SCENE_LABELS[:8]
df_breast = df_final[df_final['vote_label'].isin(breast_labels)]
df_breast.to_csv(os.path.join(OUTPUT_DIR, 'breast_positive_samples.csv'), index=False, encoding='utf-8-sig')
print(f"   ? 乳腺正样本: breast_positive_samples.csv ({len(df_breast)} 条)")

# 5.5 非乳腺样本（剔除）
df_non_breast = df_final[~df_final['vote_label'].isin(breast_labels)]
df_non_breast.to_csv(os.path.join(OUTPUT_DIR, 'non_breast_removed.csv'), index=False, encoding='utf-8-sig')
print(f"   ? 非乳腺（剔除）: non_breast_removed.csv ({len(df_non_breast)} 条)")

# ==================== 6. 报告 ====================
report_path = os.path.join(OUTPUT_DIR, 'voting_report.txt')
with open(report_path, 'w', encoding='utf-8') as f:
    f.write("=" * 70 + "\n")
    f.write("三模型标注投票报告\n")
    f.write("=" * 70 + "\n\n")
    f.write(f"总样本: {len(df_merge)} 条\n\n")
    f.write("各模型标签分布:\n")
    for name in models:
        f.write(f"  {name}:\n")
        dist = df_merge[f'scene_{name}'].value_counts()
        for label, count in dist.items():
            pct = count / len(df_merge) * 100
            f.write(f"      {label}: {count} 条 ({pct:.1f}%)\n")
    f.write(f"\n三模型完全一致: {all_same_count} 条 ({all_same_count/len(df_merge)*100:.1f}%)\n\n")
    f.write("投票结果分布:\n")
    for label, count in vote_dist.items():
        pct = count / len(df_merge) * 100
        f.write(f"  {label}: {count} 条 ({pct:.1f}%)\n")
    f.write(f"\n乳腺相关（保留）: {len(df_breast)} 条 ({len(df_breast)/len(df_merge)*100:.1f}%)\n")
    f.write(f"非乳腺（剔除）: {len(df_non_breast)} 条 ({len(df_non_breast)/len(df_merge)*100:.1f}%)\n")
    if len(df_disagreement) > 0:
        f.write(f"\n分歧样本: {len(df_disagreement)} 条 ({len(df_disagreement)/len(df_merge)*100:.1f}%)\n")

print(f"\n?? 报告已生成: {report_path}")

print("\n" + "=" * 70)
print("? 投票分析完成!")
print(f"?? 结果保存在: {OUTPUT_DIR}")
print("=" * 70)

# 显示样例
print("\n【最终标签样例】")
for _, row in df_final.head(10).iterrows():
    print(f"  {row['index']}: {row['text'][:35]}... → {row['vote_label']} (置信度: {row['vote_confidence']:.0%})")