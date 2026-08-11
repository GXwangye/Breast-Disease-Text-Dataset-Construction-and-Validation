# -*- coding: utf-8 -*-
"""
Step 9a: Cluster-label quality assessment
Evaluates clustering purity, label overlap, and mutual exclusivity

Part of the breast disease text dataset construction pipeline.
Source data: Huatuo26M-Lite medical QA dataset.

Usage:
    python 09a_cluster_quality.py [--data_dir DATA_DIR] [--output_dir OUTPUT_DIR]

Note: Update BASE_DIR below or pass --data_dir to specify your data directory.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter

# ==================== 配置 ====================
BASE_DIR = os.environ.get("BC_DATA_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CLUSTER_FILE = os.path.join(BASE_DIR, "cluster_results_optimized", "tables", "cluster_assignments.csv")
# 使用回填人工标签后的最终标签文件
LABEL_FILE = os.path.join(BASE_DIR, "voting_results", "final_labels_corrected.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "experiment_results", "cluster_label_quality")
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 70)
print("标签质量与互斥性评估 (基于无监督聚类)")
print("=" * 70)

# ==================== 1. 加载数据 ====================
print("\n[1] 加载数据...")
df_cluster = pd.read_csv(CLUSTER_FILE, encoding='utf-8-sig')
df_label = pd.read_csv(LABEL_FILE, encoding='utf-8-sig')

# 确保标签文件中包含索引列
if 'index' not in df_label.columns:
    # 如果标签文件没有索引列，尝试用行号作为索引
    print("   ?? 标签文件没有'index'列，请检查文件格式")
    print(f"   列名: {df_label.columns.tolist()}")
    exit()

print(f"   聚类数据: {len(df_cluster)} 条 (含所有文本)")
print(f"   标签数据: {len(df_label)} 条 (含A组+B组)")

# 通过 index 合并
df_merged = df_cluster.merge(df_label[['index', 'vote_label']], on='index', how='inner')
print(f"   合并后: {len(df_merged)} 条")

# 只分析有标签的样本（排除C组噪声）
df_merged = df_merged[df_merged['vote_label'] != '噪声']
print(f"   有效样本 (A组+B组): {len(df_merged)} 条")

# 获取标签列表
all_labels = sorted(df_merged['vote_label'].unique())
print(f"   标签类别: {all_labels}")

# ==================== 2. 聚类纯度分析 ====================
print("\n[2] 聚类纯度分析...")

cluster_stats = []
cluster_label_dist = {}

for cluster_id in df_merged['cluster'].unique():
    subset = df_merged[df_merged['cluster'] == cluster_id]
    total = len(subset)
    label_counts = subset['vote_label'].value_counts()
    majority_label = label_counts.index[0] if len(label_counts) > 0 else "无"
    majority_count = label_counts.max() if len(label_counts) > 0 else 0
    purity = majority_count / total if total > 0 else 0
    
    # 统计标签分布
    label_dist = label_counts.to_dict()
    
    cluster_stats.append({
        'cluster_id': cluster_id,
        'size': total,
        'majority_label': majority_label,
        'majority_count': majority_count,
        'purity': purity,
        'label_count': len(label_counts),
        'label_dist': label_dist
    })
    
    cluster_label_dist[cluster_id] = label_dist

df_cluster_stats = pd.DataFrame(cluster_stats)
df_cluster_stats = df_cluster_stats.sort_values('purity', ascending=False)

print(f"\n   聚类纯度统计:")
print(f"   平均纯度: {df_cluster_stats['purity'].mean():.4f}")
print(f"   中位数纯度: {df_cluster_stats['purity'].median():.4f}")
print(f"   最高纯度: {df_cluster_stats['purity'].max():.4f}")
print(f"   最低纯度: {df_cluster_stats['purity'].min():.4f}")

# 高纯度聚类
high_purity = df_cluster_stats[df_cluster_stats['purity'] >= 0.8]
print(f"\n   高纯度聚类 (>=0.8): {len(high_purity)} 个")
if len(high_purity) > 0:
    print("   示例:")
    for _, row in high_purity.head(5).iterrows():
        print(f"     聚类 {row['cluster_id']}: {row['majority_label']} ({row['purity']:.2%}, n={row['size']})")

# 低纯度聚类
low_purity = df_cluster_stats[df_cluster_stats['purity'] < 0.5]
print(f"\n   低纯度聚类 (<0.5): {len(low_purity)} 个")
if len(low_purity) > 0:
    print("   示例:")
    for _, row in low_purity.head(5).iterrows():
        print(f"     聚类 {row['cluster_id']}: 主要={row['majority_label']} ({row['purity']:.2%}, n={row['size']})")

# ==================== 3. 标签重叠分析 ====================
print("\n[3] 标签重叠分析...")

# 找出所有包含多个标签的聚类
multi_label_clusters = df_cluster_stats[df_cluster_stats['label_count'] > 1]
print(f"\n   包含多个标签的聚类: {len(multi_label_clusters)} 个")

# 统计哪些标签对经常出现在同一个聚类中
overlap_pairs = []

for _, row in multi_label_clusters.iterrows():
    cluster_id = row['cluster_id']
    label_dist = cluster_label_dist[cluster_id]
    # 按数量排序
    sorted_labels = sorted(label_dist.items(), key=lambda x: -x[1])
    if len(sorted_labels) >= 2:
        main_label = sorted_labels[0][0]
        main_count = sorted_labels[0][1]
        for second_label, second_count in sorted_labels[1:]:
            overlap_pairs.append({
                'cluster_id': cluster_id,
                'label1': main_label,
                'label2': second_label,
                'count1': main_count,
                'count2': second_count,
                'total': row['size']
            })

df_overlap = pd.DataFrame(overlap_pairs)
print(f"\n   重叠标签对数量: {len(df_overlap)}")

if len(df_overlap) > 0:
    # 按主标签分组统计
    print(f"\n   重叠标签对 Top 15 (按数量排序):")
    df_overlap_sorted = df_overlap.sort_values('total', ascending=False)
    for _, row in df_overlap_sorted.head(15).iterrows():
        print(f"     {row['label1']} ? {row['label2']} (聚类{row['cluster_id']}: {row['count1']}/{row['count2']}, 共{row['total']}条)")

# ==================== 4. 标签纯度（每个标签的聚类纯度） ====================
print("\n[4] 标签纯度分析...")

label_purity = {}
label_cluster_count = {}

for label in all_labels:
    subset = df_merged[df_merged['vote_label'] == label]
    total = len(subset)
    # 计算该标签的样本在多少个不同聚类中出现
    cluster_count = len(subset['cluster'].unique())
    # 计算该标签的样本中，在对应标签为主导的聚类中的比例
    dominated = 0
    for cluster_id in subset['cluster'].unique():
        cluster_subset = df_merged[df_merged['cluster'] == cluster_id]
        majority = cluster_subset['vote_label'].value_counts().index[0]
        if majority == label:
            dominated += len(cluster_subset[cluster_subset['vote_label'] == label])
    
    label_purity[label] = dominated / total if total > 0 else 0
    label_cluster_count[label] = cluster_count

print(f"\n   标签纯度 (该标签样本聚集在主导聚类中的比例):")
for label, purity in sorted(label_purity.items(), key=lambda x: -x[1]):
    cluster_cnt = label_cluster_count[label]
    total = len(df_merged[df_merged['vote_label'] == label])
    print(f"     {label}: {purity:.2%} (分散在 {cluster_cnt} 个聚类中, 共 {total} 条)")

# 识别问题标签
problem_labels = [l for l, p in label_purity.items() if p < 0.5]
if problem_labels:
    print(f"\n   ?? 纯度低于50%的标签 (可能定义模糊或标注不一致):")
    for label in problem_labels:
        print(f"     {label}: {label_purity[label]:.2%}")

# ==================== 5. 可视化 ====================
print("\n[5] 生成可视化图表...")

# 5.1 聚类纯度分布图
plt.figure(figsize=(10, 6))
purities = df_cluster_stats['purity'].values
sorted_purities = sorted(purities, reverse=True)
plt.bar(range(len(sorted_purities)), sorted_purities, color='steelblue', alpha=0.7)
plt.axhline(y=0.8, color='green', linestyle='--', label='高纯度线 (0.8)')
plt.axhline(y=0.5, color='orange', linestyle='--', label='中纯度线 (0.5)')
plt.xlabel('聚类 (按纯度排序)')
plt.ylabel('纯度')
plt.title('聚类纯度分布')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'cluster_purity_distribution.png'), dpi=300)
plt.savefig(os.path.join(OUTPUT_DIR, 'cluster_purity_distribution.svg'))
plt.close()
print(f"   ? 纯度分布图: cluster_purity_distribution.png")

# 5.2 热力图: 聚类 vs 标签 (Top 30 聚类)
top_clusters = df_cluster_stats.nlargest(30, 'size')['cluster_id'].tolist()
# 过滤掉-1
top_clusters = [c for c in top_clusters if c != -1]

df_subset = df_merged[df_merged['cluster'].isin(top_clusters)]
cross_tab = pd.crosstab(df_subset['cluster'], df_subset['vote_label'])

plt.figure(figsize=(16, 10))
sns.heatmap(cross_tab, annot=True, fmt='d', cmap='YlOrRd', 
            cbar_kws={'label': '样本数'})
plt.title('Top 30 聚类 vs 标签 (热力图)', fontsize=14)
plt.xlabel('标签')
plt.ylabel('聚类ID')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'cluster_label_heatmap.png'), dpi=300)
plt.savefig(os.path.join(OUTPUT_DIR, 'cluster_label_heatmap.svg'))
plt.close()
print(f"   ? 热力图: cluster_label_heatmap.png")

# 5.3 标签纯度条形图
plt.figure(figsize=(12, 6))
labels = list(label_purity.keys())
purities = [label_purity[l] for l in labels]
colors = ['green' if p >= 0.7 else 'orange' if p >= 0.5 else 'red' for p in purities]
bars = plt.bar(labels, purities, color=colors, alpha=0.7)
plt.axhline(y=0.7, color='green', linestyle='--', label='良好 (0.7)')
plt.axhline(y=0.5, color='orange', linestyle='--', label='临界 (0.5)')
plt.ylabel('标签纯度')
plt.title('各标签纯度 (样本集中在主导聚类中的比例)')
plt.xticks(rotation=45, ha='right')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'label_purity.png'), dpi=300)
plt.savefig(os.path.join(OUTPUT_DIR, 'label_purity.svg'))
plt.close()
print(f"   ? 标签纯度图: label_purity.png")

# ==================== 6. 生成报告 ====================
print("\n[6] 生成分析报告...")
report_path = os.path.join(OUTPUT_DIR, 'quality_assessment_report.txt')
with open(report_path, 'w', encoding='utf-8') as f:
    f.write("=" * 70 + "\n")
    f.write("标签质量与互斥性评估报告\n")
    f.write("=" * 70 + "\n\n")
    f.write(f"分析样本: {len(df_merged)} 条\n")
    f.write(f"标签类别: {len(all_labels)} 个\n\n")
    
    f.write("1. 聚类纯度统计:\n")
    f.write(f"   平均纯度: {df_cluster_stats['purity'].mean():.4f}\n")
    f.write(f"   中位数纯度: {df_cluster_stats['purity'].median():.4f}\n")
    f.write(f"   高纯度聚类 (>=0.8): {len(high_purity)} 个\n")
    f.write(f"   低纯度聚类 (<0.5): {len(low_purity)} 个\n\n")
    
    f.write("2. 标签重叠分析:\n")
    if len(df_overlap) > 0:
        f.write(f"   发现 {len(df_overlap)} 个标签重叠现象\n")
        f.write("   Top 10 重叠标签对:\n")
        for _, row in df_overlap_sorted.head(10).iterrows():
            f.write(f"     {row['label1']} ? {row['label2']}\n")
    else:
        f.write("   未发现显著的标签重叠\n\n")
    
    f.write("3. 标签纯度分析:\n")
    for label, purity in sorted(label_purity.items(), key=lambda x: -x[1]):
        cluster_cnt = label_cluster_count[label]
        total = len(df_merged[df_merged['vote_label'] == label])
        f.write(f"   {label}: {purity:.2%} ({total}条, 分散在{cluster_cnt}个聚类中)\n")
    
    if problem_labels:
        f.write(f"\n   ?? 需要关注的标签 (纯度<50%):\n")
        for label in problem_labels:
            f.write(f"     {label}\n")
    
    f.write("\n4. 结论:\n")
    if len(high_purity) / len(df_cluster_stats) > 0.5:
        f.write("   ? 大部分聚类纯度较高，标签互斥性良好\n")
    else:
        f.write("   ?? 部分聚类纯度较低，建议检查标签定义或标注一致性\n")

print(f"\n?? 报告已保存: {report_path}")

print("\n" + "=" * 70)
print("? 标签质量评估完成!")
print(f"?? 结果保存在: {OUTPUT_DIR}")
print("=" * 70)