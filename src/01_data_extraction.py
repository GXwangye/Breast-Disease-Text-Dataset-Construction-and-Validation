# -*- coding: utf-8 -*-
"""
Step 1: Extract breast disease corpus from Huatuo26M-Lite dataset
Two-step keyword filtering: core keywords -> fine-grained keyword library (91 terms)

Part of the breast disease text dataset construction pipeline.
Source data: Huatuo26M-Lite medical QA dataset.

Usage:
    python 01_data_extraction.py [--data_dir DATA_DIR] [--output_dir OUTPUT_DIR]

Note: Update BASE_DIR below or pass --data_dir to specify your data directory.
"""


import os
# ==================== 乳腺粗语料提取 + 三列导出 + 噪音数据输出 ====================
# 步骤：解析原始数据 → 两步过滤 → 导出三列CSV + 噪音数据集（核心命中但精细未命中）
import re
import json
import pandas as pd
from pathlib import Path
from collections import Counter

# ==================== 1. 路径配置 ====================
base_dir = Path(os.environ.get("BC_DATA_DIR", "."))
input_file = base_dir / "Huatuo26M-Lite_train.txt"
output_dir = base_dir / "乳腺粗语料提取结果"
output_dir.mkdir(exist_ok=True)

SEPARATOR = "=================================================="

print("=" * 70)
print("              乳腺粗语料提取 + 三列导出 + 噪音数据")
print("=" * 70)

# ==================== 2. 定义词库 ====================

CORE_KEYWORDS = {
    "乳房", "乳腺", "乳头", "乳晕", "胸部", "乳",
}

DISEASE_KEYWORDS = {
    "乳腺癌", "乳癌", "乳腺恶性肿瘤", "乳腺导管癌", "乳腺小叶癌",
    "乳腺髓样癌", "乳腺Paget病", "炎性乳癌", "隐匿性乳腺癌",
    "乳腺纤维腺瘤", "乳腺纤维瘤", "乳腺导管内乳头状瘤",
    "乳腺腺瘤", "乳腺脂肪瘤", "乳腺叶状肿瘤",
    "乳腺增生", "乳腺增生症", "乳腺囊性增生", "乳腺腺病",
    "乳腺小叶增生", "乳腺纤维囊性变",
    "乳腺炎", "急性乳腺炎", "慢性乳腺炎", "化脓性乳腺炎",
    "浆细胞性乳腺炎", "肉芽肿性乳腺炎", "非哺乳期乳腺炎", "乳痈",
    "积乳囊肿", "乳腺囊肿", "乳汁淤积", "男性乳腺发育",
    "乳头内陷", "乳腺导管扩张", "乳腺结核",
    "乳房疼痛", "乳腺疼痛", "乳腺肿物", "乳腺占位",
    "乳腺结节", "乳腺包块", "乳痛症",
    "母乳", "哺乳", "乳汁", "哺乳期", "通乳", "催乳", "回奶", "断奶"
}

TREATMENT_KEYWORDS = {
    "乳腺超声", "乳腺B超", "乳腺钼靶", "乳腺X线",
    "乳腺磁共振", "乳腺MRI", "乳腺导管造影",
    "BI-RADS",
    "乳腺穿刺", "乳腺活检", "粗针穿刺",
    "麦默通", "空心针活检", "乳腺手术活检",
    "乳腺癌根治术", "保乳手术", "乳腺区段切除",
    "乳腺肿块切除", "乳腺微创旋切", "前哨淋巴结活检",
    "乳腺放疗", "乳腺化疗", "内分泌治疗",
    "隆胸", "假体隆胸", "乳房假体", "硅胶假体",
    "自体脂肪隆胸",
    "乳腺疏通", "乳房按摩", "乳腺钼靶检查", "乳腺彩超"
}

ANATOMY_KEYWORDS = {
    "乳房", "乳腺", "乳头", "乳晕", "胸部", "双乳", "左乳", "右乳",
}

# ==================== 3. 解析原始数据为三列 ====================

def parse_block(block):
    """从文本块中提取问题、相关疾病、回答"""
    # 提取问题
    q_match = re.search(r'###\s*问题[：:]\s*(.*?)(?=\n###\s*相关疾病[：:]|\n###\s*回答[：:]|$)', block, re.DOTALL)
    question = q_match.group(1).strip() if q_match else ""
    
    # 提取相关疾病
    d_match = re.search(r'###\s*相关疾病[：:]\s*(.*?)(?=\n###\s*问题[：:]|\n###\s*回答[：:]|$)', block, re.DOTALL)
    disease = d_match.group(1).strip() if d_match else ""
    
    # 清洗：如果疾病字段包含 "回答：" 或 "###"，说明是空标签误匹配
    if disease and any(kw in disease for kw in ["回答：", "回答:", "###"]):
        disease = ""
    
    # 提取回答
    a_match = re.search(r'###\s*回答[：:]\s*(.*?)(?=\n###\s*问题[：:]|\n###\s*相关疾病[：:]|$)', block, re.DOTALL)
    answer = a_match.group(1).strip() if a_match else ""
    
    return question, disease, answer


print("\n[1] 读取原始数据并解析为三列...")

with open(input_file, 'r', encoding='utf-8') as f:
    content = f.read()

blocks = content.split(SEPARATOR)
blocks = [b.strip() for b in blocks if b.strip()]
print(f"    ? 总数据块数：{len(blocks)}")

# 解析所有数据
all_data = []
empty_disease_count = 0

for block in blocks:
    q, d, a = parse_block(block)
    all_data.append({
        "问题": q,
        "相关疾病": d,
        "回答": a,
        "block": block
    })
    if d == "":
        empty_disease_count += 1

print(f"    ? 解析完成，共 {len(all_data)} 条")
print(f"    ? 相关疾病为空：{empty_disease_count} 条")

# 显示样例
print("\n    【解析样例】")
for i in range(min(3, len(all_data))):
    item = all_data[i]
    print(f"\n    --- 样例 {i+1} ---")
    print(f"    问题：{item['问题'][:50]}...")
    print(f"    相关疾病：{item['相关疾病'] if item['相关疾病'] else '(空)'}")
    print(f"    回答：{item['回答'][:50]}...")

# ==================== 4. 保存解析后的原始数据 ====================
print("\n[2] 保存解析后的原始数据（JSON格式）...")

json_output = output_dir / "结构化数据.json"
with open(json_output, 'w', encoding='utf-8') as f:
    json.dump(all_data, f, ensure_ascii=False, indent=2)
print(f"    ?? 保存至：{json_output}")

# ==================== 5. 第一步：核心关键词过滤 ====================
print("\n[3] 第一步：核心关键词过滤...")

def core_filter(text):
    if not text:
        return False
    for kw in CORE_KEYWORDS:
        if kw in text:
            return True
    return False

step1_data = []
for item in all_data:
    full_text = item["问题"] + " " + item["相关疾病"] + " " + item["回答"]
    if core_filter(full_text):
        step1_data.append(item)

print(f"    ? 核心关键词命中：{len(step1_data)} 条 ({len(step1_data)/len(all_data)*100:.2f}%)")

step1_file = output_dir / "乳腺粗语料_第一步_核心过滤.txt"
with open(step1_file, 'w', encoding='utf-8') as f:
    for item in step1_data:
        f.write(item["block"] + "\n")
        f.write(SEPARATOR + "\n")
print(f"    ?? 保存至：{step1_file}")

# ==================== 6. 第二步：精细词库过滤 ====================
print("\n[4] 第二步：精细词库过滤...")

def fine_filter(text):
    if not text:
        return False, None, None
    for kw in DISEASE_KEYWORDS:
        if kw in text:
            return True, "disease", kw
    for kw in TREATMENT_KEYWORDS:
        if kw in text:
            return True, "treatment", kw
    for kw in ANATOMY_KEYWORDS:
        if kw in text:
            return True, "anatomy", kw
    return False, None, None

step2_data = []
step1_missed = []  # 核心命中但精细未命中（噪音数据）
step2_hit_stats = Counter()

for item in step1_data:
    full_text = item["问题"] + " " + item["相关疾病"] + " " + item["回答"]
    is_match, source, kw = fine_filter(full_text)
    if is_match:
        step2_data.append(item)
        step2_hit_stats[(source, kw)] += 1
    else:
        step1_missed.append(item)

print(f"    ? 精细词库命中：{len(step2_data)} 条 ({len(step2_data)/len(step1_data)*100:.2f}%)")
print(f"    ?? 噪音数据（核心命中但精细未命中）：{len(step1_missed)} 条")

# ==================== 7. 导出正样本三列CSV（精细过滤结果） ====================
print("\n[5] 导出正样本三列CSV...")

df_rows = []
for new_idx, item in enumerate(step2_data, start=1):
    df_rows.append({
        "样本序号": new_idx,
        "问题": item["问题"],
        "相关疾病": item["相关疾病"],
        "回答": item["回答"]
    })
df = pd.DataFrame(df_rows)

csv_output = output_dir / "train_data.csv"
df.to_csv(csv_output, index=False, encoding='utf-8-sig')
print(f"    ?? 正样本训练数据：{csv_output}")
print(f"       共 {len(df)} 条记录")

# 保存仅问题文本（正样本）
question_only = output_dir / "train_questions_only.txt"
with open(question_only, 'w', encoding='utf-8') as f:
    for new_idx, item in enumerate(step2_data, start=1):
        f.write(f"{new_idx}\t{item['问题']}\n")
print(f"    ?? 仅问题文本（样本序号\t问题）：{question_only}")

# 保存正样本完整块文本
step2_file = output_dir / "乳腺粗语料_第二步_精细过滤.txt"
with open(step2_file, 'w', encoding='utf-8') as f:
    for item in step2_data:
        f.write(item["block"] + "\n")
        f.write(SEPARATOR + "\n")
print(f"    ?? 正样本完整块文本：{step2_file}")

# ==================== 8. 导出噪音数据集（核心命中但精细未命中） ====================
print("\n[6] 导出噪音数据集...")

# 8.1 噪音三列CSV（含连续新序号）
noise_rows = []
for new_idx, item in enumerate(step1_missed, start=1):
    noise_rows.append({
        "样本序号": new_idx,
        "问题": item["问题"],
        "相关疾病": item["相关疾病"],
        "回答": item["回答"]
    })
df_noise = pd.DataFrame(noise_rows)

noise_csv = output_dir / "noise_data.csv"
df_noise.to_csv(noise_csv, index=False, encoding='utf-8-sig')
print(f"    ?? 噪音数据集（CSV）：{noise_csv}")
print(f"       共 {len(df_noise)} 条记录")

# 8.2 噪音仅问题文本（带序号）
noise_question_only = output_dir / "noise_questions_only.txt"
with open(noise_question_only, 'w', encoding='utf-8') as f:
    for new_idx, item in enumerate(step1_missed, start=1):
        f.write(f"{new_idx}\t{item['问题']}\n")
print(f"    ?? 噪音仅问题文本（序号\t问题）：{noise_question_only}")

# 8.3 噪音完整块文本
noise_block_file = output_dir / "乳腺粗语料_噪音_核心命中未精细过滤.txt"
with open(noise_block_file, 'w', encoding='utf-8') as f:
    for item in step1_missed:
        f.write(item["block"] + "\n")
        f.write(SEPARATOR + "\n")
print(f"    ?? 噪音完整块文本：{noise_block_file}")

# ==================== 9. 统计报告 ====================
print("\n" + "=" * 70)
print("                    统计报告")
print("=" * 70)

print(f"\n【总体统计】")
print(f"  原始数据总量        : {len(all_data)}")
print(f"  第一步（核心过滤）  : {len(step1_data)} ({len(step1_data)/len(all_data)*100:.2f}%)")
print(f"  第二步（精细过滤）  : {len(step2_data)} ({len(step2_data)/len(step1_data)*100:.2f}%)")
print(f"  噪音（核心-精细差） : {len(step1_missed)} ({len(step1_missed)/len(step1_data)*100:.2f}%)")

print(f"\n【第二步匹配来源】")
source_counts = Counter()
for (source, kw), count in step2_hit_stats.most_common():
    source_counts[source] += count

source_name = {"disease": "① 疾病词", "treatment": "② 诊疗词", "anatomy": "③ 解剖词"}
for source, count in source_counts.most_common():
    print(f"  {source_name.get(source, source)}: {count} ({count/len(step2_data)*100:.2f}%)")

print(f"\n【命中Top 10】")
for (source, kw), count in step2_hit_stats.most_common(10):
    label = {"disease": "疾病", "treatment": "诊疗", "anatomy": "解剖"}.get(source, source)
    print(f"  [{label}] {kw}: {count}次")

# ==================== 10. 保存词库 ====================
fine_lib_file = output_dir / "精细词库.json"
with open(fine_lib_file, 'w', encoding='utf-8') as f:
    json.dump({
        "疾病词库": sorted(list(DISEASE_KEYWORDS)),
        "诊疗词库": sorted(list(TREATMENT_KEYWORDS)),
        "解剖词库": sorted(list(ANATOMY_KEYWORDS)),
    }, f, ensure_ascii=False, indent=2)
print(f"\n?? 精细词库已保存至：{fine_lib_file}")

# ==================== 11. 完成 ====================
print("\n" + "=" * 70)
print("                          ? 完成！")
print("=" * 70)

print(f"\n?? 输出文件汇总：")
print(f"  1. 结构化数据（JSON）        : {json_output}")
print(f"  2. 第一步结果（核心过滤）    : {step1_file}")
print(f"  3. 正样本完整块文本           : {step2_file}")
print(f"  4. 正样本训练数据（CSV）     : {csv_output} 【连续新序号】")
print(f"  5. 正样本仅问题文本（序号）   : {question_only}")
print(f"  6. 噪音数据集（CSV）         : {noise_csv} 【连续新序号】")
print(f"  7. 噪音仅问题文本（序号）     : {noise_question_only}")
print(f"  8. 噪音完整块文本             : {noise_block_file}")
print(f"  9. 精细词库                  : {fine_lib_file}")