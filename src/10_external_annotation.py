# -*- coding: utf-8 -*-
"""
Step 10: External data annotation and 6-class label mapping
Processes medQA1/cMedQA2, maps 10-class labels to 5-class + noise schema

Part of the breast disease text dataset construction pipeline.
Source data: Huatuo26M-Lite medical QA dataset.

Usage:
    python 10_external_annotation.py [--data_dir DATA_DIR] [--output_dir OUTPUT_DIR]

Note: Update BASE_DIR below or pass --data_dir to specify your data directory.
"""

import os
import pandas as pd

BASE_DIR = os.environ.get("BC_DATA_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
INPUT_DIR = os.path.join(BASE_DIR, "外部数据人工标注")
OUTPUT_DIR = os.path.join(BASE_DIR, "外部数据人工标注")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 文件列表
FILES = {
    "medqa1": os.path.join(INPUT_DIR, "medqa1_voting_results.csv"),
    "cmedqa2": os.path.join(INPUT_DIR, "cmedqa2_voting_results.csv"),
}

# 6类标签映射（与内部数据完全一致）
LABEL_MAPPING = {
    # 合并为"乳腺疾病症状咨询"
    "乳腺症状咨询": "乳腺疾病症状咨询",
    "乳腺疾病诊断": "乳腺疾病症状咨询",
    "乳腺检查解读": "乳腺疾病症状咨询",
    "乳腺术后随访": "乳腺疾病症状咨询",
    "乳腺治疗方案": "乳腺疾病症状咨询",
    # 保持不变
    "乳腺癌专项": "乳腺癌",
    "哺乳期管理": "哺乳期管理",
    # 重命名
    "乳房外形/美容": "乳房美容",
    # 合并到"非乳腺医疗问题"
    "非乳腺医疗问题": "非乳腺医疗问题",
    "边界模糊": "非乳腺医疗问题",
    "噪声": "非乳腺医疗问题"
}

# 新标签列表
NEW_LABELS = ["乳腺疾病症状咨询", "乳腺癌", "哺乳期管理", "乳房美容", "非乳腺医疗问题"]

print("=" * 70)
print("外部数据标签合并与6类映射")
print("=" * 70)

def process_file(file_path):
    """处理单个外部数据文件"""
    print(f"\n处理文件: {os.path.basename(file_path)}")
    
    df = pd.read_csv(file_path, encoding='utf-8-sig')
    print(f"   原始行数: {len(df)}")
    print(f"   列名: {df.columns.tolist()}")
    
    # ==================== 1. 检查必要列 ====================
    if 'vote_label' not in df.columns:
        print("   ? 未找到 'vote_label' 列")
        return None
    
    # ==================== 2. 查找人工审核列 ====================
    human_col = None
    for col in df.columns:
        if '人工审核' in col:
            human_col = col
            break
        if '人工标签' in col:
            human_col = col
            break
    
    # ==================== 3. 回填人工审核结果 ====================
    if human_col is not None:
        print(f"   使用人工审核列: {human_col}")
        mask = df[human_col].notna() & (df[human_col] != "")
        if mask.sum() > 0:
            df.loc[mask, 'vote_label'] = df.loc[mask, human_col]
            print(f"   ? 回填了 {mask.sum()} 条人工审核结果")
            
            # 显示人工审核的标签分布
            print("\n   人工审核标签分布:")
            for label, count in df.loc[mask, human_col].value_counts().items():
                print(f"      {label}: {count} 条")
        else:
            print("   ?? 人工审核列为空，无回填")
    else:
        print("   ?? 未找到人工审核列，使用原始 vote_label")

    # ==================== 4. 应用6类标签映射 ====================
    df['final_label'] = df['vote_label'].map(LABEL_MAPPING)
    
    # 检查未映射的标签
    unmapped = df[df['final_label'].isna()]
    if len(unmapped) > 0:
        print(f"   ?? 发现 {len(unmapped)} 条未映射的标签:")
        for label in unmapped['vote_label'].unique():
            print(f"      {label}")
        df['final_label'] = df['final_label'].fillna("非乳腺医疗问题")
    else:
        print("   ? 所有标签已成功映射")
    
    # ==================== 5. 统计新标签分布 ====================
    print("\n   6类标签分布:")
    for label in NEW_LABELS:
        count = len(df[df['final_label'] == label])
        if count > 0:
            print(f"      {label}: {count} 条 ({count/len(df)*100:.1f}%)")
    
    # ==================== 6. 保存处理后的文件 ====================
    base_name = os.path.splitext(os.path.basename(file_path))[0]
    output_path = os.path.join(OUTPUT_DIR, f"{base_name}_6class.csv")
    
    # 保留原始列，新增 final_label
    df.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"\n   ? 已保存至: {output_path}")
    
    # ==================== 7. 生成统计报告 ====================
    report_path = os.path.join(OUTPUT_DIR, f"{base_name}_6class_report.txt")
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 70 + "\n")
        f.write(f"外部数据标签处理报告: {base_name}\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"总样本: {len(df)} 条\n")
        f.write(f"人工审核回填: {mask.sum() if human_col else 0} 条\n\n")
        f.write("6类标签分布:\n")
        for label in NEW_LABELS:
            count = len(df[df['final_label'] == label])
            if count > 0:
                f.write(f"  {label}: {count} 条 ({count/len(df)*100:.1f}%)\n")
    
    print(f"   ?? 报告已保存: {report_path}")
    
    return df

# ==================== 主流程 ====================
all_dfs = {}
for name, path in FILES.items():
    if os.path.exists(path):
        df = process_file(path)
        if df is not None:
            all_dfs[name] = df
    else:
        print(f"? 文件不存在: {path}")

print("\n" + "=" * 70)
print("? 外部数据处理完成!")
print(f"?? 输出目录: {OUTPUT_DIR}")
print("=" * 70)