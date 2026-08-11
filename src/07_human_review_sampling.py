# -*- coding: utf-8 -*-
"""
Step 7: Sample generation for human review
100% of fully-disagreed samples + 5% of partially-agreed samples

Part of the breast disease text dataset construction pipeline.
Source data: Huatuo26M-Lite medical QA dataset.

Usage:
    python 07_human_review_sampling.py [--data_dir DATA_DIR] [--output_dir OUTPUT_DIR]

Note: Update BASE_DIR below or pass --data_dir to specify your data directory.
"""

import os
import pandas as pd
import numpy as np
from collections import Counter

# ==================== 配置 ====================
BASE_DIR = os.environ.get("BC_DATA_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
INPUT_FILE = os.path.join(BASE_DIR, "voting_results", "voting_results.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "human_review_samples")
os.makedirs(OUTPUT_DIR, exist_ok=True)

np.random.seed(42)

print("=" * 70)
print("人工审核抽样（CSV输出）")
print("=" * 70)

# ==================== 读取数据 ====================
print("\n[1] 读取投票结果...")
df = pd.read_csv(INPUT_FILE, encoding='utf-8-sig')
print(f"   总样本: {len(df)} 条")

models = ['glm4', 'llama3', 'deepseek']
scene_cols = [f'scene_{m}' for m in models]

# ==================== 分类样本 ====================
print("\n[2] 分类样本...")

df_all_same = df[
    (df[scene_cols[0]] == df[scene_cols[1]]) &
    (df[scene_cols[1]] == df[scene_cols[2]])
].copy()
print(f"   完全一致: {len(df_all_same)} 条")

mask_two_same = (
    ((df[scene_cols[0]] == df[scene_cols[1]]) & (df[scene_cols[1]] != df[scene_cols[2]])) |
    ((df[scene_cols[0]] == df[scene_cols[2]]) & (df[scene_cols[2]] != df[scene_cols[1]])) |
    ((df[scene_cols[1]] == df[scene_cols[2]]) & (df[scene_cols[2]] != df[scene_cols[0]]))
)
df_two_same = df[mask_two_same].copy()
print(f"   两两一致: {len(df_two_same)} 条")

mask_all_diff = (
    (df[scene_cols[0]] != df[scene_cols[1]]) &
    (df[scene_cols[1]] != df[scene_cols[2]]) &
    (df[scene_cols[0]] != df[scene_cols[2]])
)
df_all_diff = df[mask_all_diff].copy()
print(f"   完全不一致: {len(df_all_diff)} 条")

total_classified = len(df_all_same) + len(df_two_same) + len(df_all_diff)
print(f"\n   分类合计: {total_classified} 条")

# ==================== 抽样 ====================
print("\n[3] 抽样...")

sample_all_diff = df_all_diff.copy()
print(f"   完全不一致: 全部抽取 {len(sample_all_diff)} 条")

sample_size_two_same = max(1, int(len(df_two_same) * 0.05))
sample_two_same = df_two_same.sample(n=sample_size_two_same, random_state=42)
print(f"   两两一致: 抽取 {len(sample_two_same)} 条 ({sample_size_two_same/len(df_two_same)*100:.1f}%)")

df_sample = pd.concat([sample_all_diff, sample_two_same], ignore_index=True)
print(f"\n   抽样总计: {len(df_sample)} 条")

# ==================== 添加辅助信息 ====================
print("\n[4] 添加辅助信息...")

def get_consensus_type(row):
    votes = [row[scene_cols[0]], row[scene_cols[1]], row[scene_cols[2]]]
    if votes[0] == votes[1] == votes[2]:
        return "完全一致"
    elif votes[0] == votes[1] or votes[0] == votes[2] or votes[1] == votes[2]:
        return "两两一致"
    else:
        return "完全不一致"

def get_majority_vote(row):
    votes = [row[scene_cols[0]], row[scene_cols[1]], row[scene_cols[2]]]
    counter = Counter(votes)
    if len(counter) == 3:
        return "待人工判断"
    return counter.most_common(1)[0][0]

df_sample['consensus_type'] = df_sample.apply(get_consensus_type, axis=1)
df_sample['majority_vote'] = df_sample.apply(get_majority_vote, axis=1)
df_sample['人工审核结果'] = ""
df_sample['人工备注'] = ""

def get_vote_detail(row):
    return f"{row[scene_cols[0]]} / {row[scene_cols[1]]} / {row[scene_cols[2]]}"

df_sample['模型标签详情'] = df_sample.apply(get_vote_detail, axis=1)

# ==================== 保存为CSV ====================
print("\n[5] 保存结果...")

cols_to_keep = [
    'index', 'text', 
    '模型标签详情', 
    'majority_vote', 
    'vote_confidence',
    'consensus_type',
    '人工审核结果', 
    '人工备注'
]
df_output = df_sample[cols_to_keep].copy()

csv_file = os.path.join(OUTPUT_DIR, 'human_review_samples.csv')
df_output.to_csv(csv_file, index=False, encoding='utf-8-sig')
print(f"   ? 审核样本（CSV）: {csv_file}")

# 同时保存为 Excel（如果 openpyxl 可用，否则跳过）
try:
    import openpyxl
    excel_file = os.path.join(OUTPUT_DIR, 'human_review_samples.xlsx')
    df_output.to_excel(excel_file, index=False, engine='openpyxl')
    print(f"   ? 审核样本（Excel）: {excel_file}")
except ImportError:
    print("   ?? openpyxl 未安装，已导出 CSV 格式。如需 Excel，请运行: pip install openpyxl")

# ==================== 报告 ====================
report_file = os.path.join(OUTPUT_DIR, 'sampling_report.txt')
with open(report_file, 'w', encoding='utf-8') as f:
    f.write("=" * 70 + "\n")
    f.write("人工审核抽样报告\n")
    f.write("=" * 70 + "\n\n")
    f.write(f"总样本: {len(df)} 条\n\n")
    f.write("分类统计:\n")
    f.write(f"  完全一致: {len(df_all_same)} 条 ({len(df_all_same)/len(df)*100:.1f}%)\n")
    f.write(f"  两两一致: {len(df_two_same)} 条 ({len(df_two_same)/len(df)*100:.1f}%)\n")
    f.write(f"  完全不一致: {len(df_all_diff)} 条 ({len(df_all_diff)/len(df)*100:.1f}%)\n\n")
    f.write("抽样统计:\n")
    f.write(f"  完全不一致(全部抽取): {len(sample_all_diff)} 条\n")
    f.write(f"  两两一致(5%抽取): {len(sample_two_same)} 条\n")
    f.write(f"  抽样总计: {len(df_sample)} 条\n\n")
    f.write("抽样率:\n")
    f.write(f"  占全部样本: {len(df_sample)/len(df)*100:.1f}%\n")
    f.write(f"  占不一致样本: {len(df_sample)/(len(df_two_same)+len(df_all_diff))*100:.1f}%\n")

print(f"   ? 报告: {report_file}")

# ==================== 预览 ====================
print("\n[6] 审核样例预览...")

print("\n【完全不一致样例（需重点审核）】")
for _, row in df_sample[df_sample['consensus_type'] == '完全不一致'].head(5).iterrows():
    print(f"  {row['index']}: {row['text'][:40]}...")
    print(f"    {row['模型标签详情']}")

print("\n【两两一致样例】")
for _, row in df_sample[df_sample['consensus_type'] == '两两一致'].head(5).iterrows():
    print(f"  {row['index']}: {row['text'][:40]}...")
    print(f"    {row['模型标签详情']} → 多数: {row['majority_vote']}")

print("\n" + "=" * 70)
print("? 抽样完成!")
print(f"?? 审核文件: {csv_file}")
print(f"?? 报告: {report_file}")
print("=" * 70)

print("\n?? 审核说明:")
print("  1. 打开 CSV 文件（Excel 可直接打开）")
print("  2. 查看 '模型标签详情' 列（格式：GLM4 / Llama3 / DeepSeek）")
print("  3. 在 '人工审核结果' 列填入您判断的正确标签")
print("  4. 如有需要，在 '人工备注' 列说明判断依据")
print("  5. 保存文件后，后续可进行一致性分析")