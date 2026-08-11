# -*- coding: utf-8 -*-
"""
Step 5c: Scene classification using DeepSeek-R1:8B via Ollama API
Disables thinking process for faster inference, same 10-label schema

Part of the breast disease text dataset construction pipeline.
Source data: Huatuo26M-Lite medical QA dataset.

Usage:
    python 05c_llm_labeling_deepseek.py [--data_dir DATA_DIR] [--output_dir OUTPUT_DIR]

Note: Update BASE_DIR below or pass --data_dir to specify your data directory.
"""

import os
import json
import time
import pandas as pd
import itertools
import requests
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# ==================== 配置 ====================
MODEL_NAME = "deepseek-r1:8b"
OUT_SUFFIX = "deepseek_scene"

# 四端口轮询
OLLAMA_ENDPOINTS = [
    "http://127.0.0.1:11434/api/generate",
    "http://127.0.0.1:11435/api/generate",
    "http://127.0.0.1:11436/api/generate",
    "http://127.0.0.1:11437/api/generate",
]

# 输入：带序号的原始问题文本
INPUT_FILE = os.path.join(BASE_DIR, r"乳腺粗语料提取结果\train_questions_only.txt")
OUTPUT_DIR = os.path.join(BASE_DIR, r"deepseek_scene_classification")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 聚类结果路径
CLUSTER_FILE = os.path.join(BASE_DIR, r"cluster_results_optimized\tables\cluster_assignments.csv")

MAX_WORKERS = 8
MAX_RETRIES = 3

print("=" * 70)
print("DeepSeek-R1:8B 场景分类标注（关闭思考）")
print("=" * 70)
print(f"模型: {MODEL_NAME}")
print(f"输入: {INPUT_FILE}")

# ==================== 10个互斥场景标签 ====================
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

# ==================== 提示词 ====================
PROMPT = """你是医学标注专家。判断患者问题的场景类别，只输出类别名称，不要其他内容。

类别：
- 乳腺症状咨询：描述乳房硬块、疼痛、溢液等症状，问正不正常
- 乳腺疾病诊断：已有检查报告或诊断，问是不是某病
- 乳腺治疗方案：问怎么治疗、要不要手术、用什么药
- 乳腺检查解读：问B超、钼靶、穿刺报告结果什么意思
- 乳腺癌专项：明确提到乳腺癌，咨询治疗、复查、预后
- 哺乳期管理：哺乳期奶水不足、通乳、乳腺炎、断奶
- 乳腺术后随访：乳腺手术后复查、恢复、注意事项
- 乳房外形/美容：隆胸、下垂、大小、发育咨询
- 非乳腺医疗问题：完全不涉及乳房/乳腺/哺乳
- 边界模糊：无法明确归类

患者问题：{text}
类别："""

def build_prompt(text):
    return PROMPT.format(text=text[:300])

# ==================== 读取带序号的数据 ====================
print("\n[1] 读取数据...")

indices = []
texts = []

with open(INPUT_FILE, 'r', encoding='utf-8') as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        parts = line.split('\t', maxsplit=1)
        if len(parts) == 2 and parts[0].isdigit():
            indices.append(int(parts[0]))
            texts.append(parts[1].strip())
        else:
            indices.append(len(indices) + 1)
            texts.append(line)

print(f"   加载 {len(texts):,} 条文本")
print(f"   序号范围: {min(indices)} - {max(indices)}")

# ==================== API调用（关闭思考） ====================
endpoint_cycle = itertools.cycle(OLLAMA_ENDPOINTS)
lock = Lock()
stats = {'total': 0, 'success': 0, 'failed': 0, 'empty': 0}

def call_deepseek(text, retry=0):
    url = next(endpoint_cycle)
    payload = {
        "model": MODEL_NAME,
        "prompt": build_prompt(text),
        "stream": False,
        "think": False,  # 关闭 DeepSeek-R1 的思考过程
        "options": {
            "temperature": 0.0,
            "num_predict": 40,
            "top_p": 0.9
        }
    }
    
    with lock:
        stats['total'] += 1
    
    try:
        r = requests.post(url, json=payload, timeout=120)
        r.raise_for_status()
        content = r.json().get('response', '').strip()
        
        if not content:
            with lock:
                stats['empty'] += 1
            if retry < MAX_RETRIES:
                time.sleep(2)
                return call_deepseek(text, retry + 1)
            return "边界模糊"
        
        # 清理可能残留的思考标签（以防 think=False 未生效）
        if "<think>" in content:
            content = re.sub(r'<think>.*?</think>', '', content, flags=re.DOTALL).strip()
        
        content = content.strip('"').strip("'").strip()
        
        # 精确匹配场景标签
        for label in SCENE_LABELS:
            if label in content:
                with lock:
                    stats['success'] += 1
                return label
        
        # 无法匹配，归为边界模糊
        with lock:
            stats['success'] += 1
        return "边界模糊"
        
    except Exception as e:
        with lock:
            stats['failed'] += 1
        if retry < MAX_RETRIES:
            time.sleep(2)
            return call_deepseek(text, retry + 1)
        return "边界模糊"

# ==================== 测试 ====================
print("\n[2] 测试标注...")
test_texts = [
    "乳房有硬块，不疼，需要做什么检查？",
    "月经推迟十天，乳房胀痛",
    "胸口闷痛，心脏检查正常",
    "尖锐湿疣会复发吗？",
    "新生儿黄疸怎么办？",
    "乳腺增生需要吃药吗？",
    "哺乳期奶水不够怎么办？",
    "B超显示乳腺结节3类，严重吗？",
    "乳腺癌术后多久复查？",
    "乙肝小三阳可以母乳喂养吗？"
]
for t in test_texts:
    label = call_deepseek(t)
    print(f"  {t[:25]}... → {label}")

# ==================== 批量标注 ====================
print(f"\n[3] 标注 {len(texts):,} 条文本...")

results = []
label_counter = Counter()

def process_item(idx, text):
    label = call_deepseek(text)
    return idx, text, label

with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
    futures = [executor.submit(process_item, idx, text) for idx, text in zip(indices, texts)]
    for future in as_completed(futures):
        idx, text, label = future.result()
        results.append({
            'index': idx,
            'text': text,
            'scene': label
        })
        label_counter[label] += 1
        if len(results) % 200 == 0:
            print(f"   进度: {len(results)}/{len(texts)}")

print(f"   标注完成: {len(results)} 条")

# ==================== 保存结果 ====================
print("\n[4] 保存结果...")

df_scene = pd.DataFrame(results)
df_scene = df_scene.sort_values('index').reset_index(drop=True)

df_scene.to_csv(
    os.path.join(OUTPUT_DIR, 'scene_labels_deepseek.csv'),
    index=False, encoding='utf-8-sig'
)
print(f"   ? 场景标签: scene_labels_deepseek.csv")

# ==================== 关联聚类结果 ====================
print("\n[5] 关联聚类结果...")

try:
    df_cluster = pd.read_csv(CLUSTER_FILE, encoding='utf-8-sig')
    print(f"   读取聚类结果: {len(df_cluster)} 条")
    
    df_merged = df_scene.merge(df_cluster, on='index', how='left')
    df_merged.to_csv(
        os.path.join(OUTPUT_DIR, 'scene_cluster_merged_deepseek.csv'),
        index=False, encoding='utf-8-sig'
    )
    print(f"   ? 合并结果: scene_cluster_merged_deepseek.csv")
    
    # 交叉表
    cross_tab = pd.crosstab(df_merged['scene'], df_merged['cluster'])
    cross_tab.to_csv(
        os.path.join(OUTPUT_DIR, 'scene_cluster_cross_tab_deepseek.csv'),
        encoding='utf-8-sig'
    )
    print(f"   ? 交叉表: scene_cluster_cross_tab_deepseek.csv")
    
except FileNotFoundError:
    print(f"   ?? 聚类文件不存在: {CLUSTER_FILE}")

# ==================== 统计报告 ====================
print("\n" + "=" * 70)
print("统计报告")
print("=" * 70)

print(f"\n总文本: {len(df_scene):,} 条")
print(f"\n【场景分布】")
for label, count in label_counter.most_common():
    pct = count / len(df_scene) * 100
    is_breast = "?" if label in SCENE_LABELS[:8] else "?"
    print(f"   {is_breast} {label}: {count} 条 ({pct:.1f}%)")

breast_labels = SCENE_LABELS[:8]
breast_count = sum(df_scene['scene'].isin(breast_labels))
print(f"\n乳腺相关（保留）: {breast_count} 条 ({breast_count/len(df_scene)*100:.1f}%)")
print(f"非乳腺（剔除）: {len(df_scene) - breast_count} 条 ({(len(df_scene)-breast_count)/len(df_scene)*100:.1f}%)")

print(f"\n【API统计】")
print(f"   总请求: {stats['total']}")
print(f"   成功: {stats['success']}")
print(f"   失败: {stats['failed']}")
print(f"   空返回: {stats['empty']}")

print("\n" + "=" * 70)
print("? DeepSeek-R1:8B 标注完成!")
print(f"?? 结果保存在: {OUTPUT_DIR}")
print("=" * 70)

# 显示样例
print("\n【标注样例】")
for _, row in df_scene.head(15).iterrows():
    print(f"  {row['index']}: {row['text'][:40]}... → {row['scene']}")