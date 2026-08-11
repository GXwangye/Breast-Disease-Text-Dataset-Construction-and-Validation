# -*- coding: utf-8 -*-
"""
Step 3: LDA topic modeling for corpus structure exploration
Grid search k=2-15, optimizes C_v coherence and perplexity

Part of the breast disease text dataset construction pipeline.
Source data: Huatuo26M-Lite medical QA dataset.

Usage:
    python 03_lda_topic_modeling.py [--data_dir DATA_DIR] [--output_dir OUTPUT_DIR]

Note: Update BASE_DIR below or pass --data_dir to specify your data directory.
"""


import os
import re
import jieba
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pyLDAvis
import pyLDAvis.gensim_models
from gensim import corpora, models
from gensim.models.coherencemodel import CoherenceModel
from pathlib import Path

# ====================== 路径配置 ======================
base_dir = Path(os.environ.get("BC_DATA_DIR", "."))
# 语料文件（在乳腺粗语料提取结果内部）
question_file = base_dir / "乳腺粗语料提取结果" / "train_questions_only.txt"
# 停用词
stopword_path = base_dir / "custom_stopwords.txt"
# LDA输出目录：与【乳腺粗语料提取结果】平级
output_dir = base_dir / "乳腺LDA主题分析结果"
output_dir.mkdir(exist_ok=True)

# LDA寻优区间，可根据数据量调整
MIN_TOPIC = 2
MAX_TOPIC = 15
STEP = 1

# ====================== 加载停用词 ======================
def load_stopwords(filepath):
    stop_words = set()
    if filepath.exists():
        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                w = line.strip()
                if w:
                    stop_words.add(w)
    # 补充标点符号
    stop_words.update(["？", "。", "，", "！", "；", "：", "、", "(", ")", "（", "）", " ", "\t"])
    return stop_words

stop_words = load_stopwords(stopword_path)

# ====================== 读取问题文本 ======================
def read_question_txt(filepath):
    data = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t", maxsplit=1)
            if len(parts) == 2:
                idx, q = parts
                data.append({"样本序号": idx, "question": q})
    df = pd.DataFrame(data)
    print(f"? 读取问题总数：{len(df)}")
    return df

df_ques = read_question_txt(question_file)

# ====================== 中文分词+过滤 ======================
def tokenize(text):
    text = re.sub(r"\s+", "", text)
    words = jieba.lcut(text)
    # 保留长度≥2、不在停用词内
    words = [w for w in words if len(w) >= 2 and w not in stop_words]
    return words

df_ques["tokens"] = df_ques["question"].apply(tokenize)
# 删除分词后为空的样本
df_ques = df_ques[df_ques["tokens"].str.len() > 0].reset_index(drop=True)
print(f"? 有效分词样本：{len(df_ques)}")

# 构建词典、词袋语料
dictionary = corpora.Dictionary(df_ques["tokens"])
# 过滤极端词频：至少出现2次，不超过60%文档
dictionary.filter_extremes(no_below=2, no_above=0.6)
corpus = [dictionary.doc2bow(doc) for doc in df_ques["tokens"]]
print(f"? 词典词汇量：{len(dictionary)}")

# ====================== 遍历主题数，计算一致性&困惑度 ======================
topic_range = list(range(MIN_TOPIC, MAX_TOPIC + 1, STEP))
coherence_scores = []
perplexity_scores = []

print("\n===== 开始遍历主题数寻优 =====")
for k in topic_range:
    print(f"正在训练主题数 k = {k}")
    lda = models.LdaModel(
        corpus=corpus,
        id2word=dictionary,
        num_topics=k,
        random_state=42,
        passes=15,
        alpha="auto",
        eta="auto"
    )
    # 困惑度
    perp = lda.log_perplexity(corpus)
    perplexity_scores.append(perp)
    # C_v一致性
    cm = CoherenceModel(model=lda, texts=df_ques["tokens"], dictionary=dictionary, coherence="c_v")
    coh = cm.get_coherence()
    coherence_scores.append(coh)
    print(f"k={k} | 困惑度={perp:.4f} | Coherence={coh:.4f}")

# 选出最优主题数：Coherence最大
best_idx = np.argmax(coherence_scores)
optimal_k = topic_range[best_idx]
print(f"\n?? 最优主题数：{optimal_k}")
print(f"对应Coherence：{coherence_scores[best_idx]:.4f}，困惑度：{perplexity_scores[best_idx]:.4f}")

# ====================== 绘制寻优曲线 ======================
plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

ax1.plot(topic_range, coherence_scores, marker="o", linewidth=2)
ax1.set_xlabel("主题数量")
ax1.set_ylabel("Coherence 一致性")
ax1.set_title("主题一致性曲线（越高越好）")
ax1.axvline(x=optimal_k, color="red", linestyle="--", label=f"最优 k={optimal_k}")
ax1.legend()
ax1.grid(True)

ax2.plot(topic_range, perplexity_scores, marker="o", linewidth=2, color="darkorange")
ax2.set_xlabel("主题数量")
ax2.set_ylabel("Log Perplexity 困惑度")
ax2.set_title("困惑度曲线（越低越好）")
ax2.axvline(x=optimal_k, color="red", linestyle="--", label=f"最优 k={optimal_k}")
ax2.legend()
ax2.grid(True)

plt.tight_layout()
plt.savefig(output_dir / "LDA_主题寻优曲线.png", dpi=300, bbox_inches="tight")
plt.close()
print(f"? 寻优曲线图已保存")

# ====================== 训练最优LDA模型 ======================
print(f"\n===== 训练最优模型 k={optimal_k} =====")
best_lda = models.LdaModel(
    corpus=corpus,
    id2word=dictionary,
    num_topics=optimal_k,
    random_state=42,
    passes=15,
    alpha="auto",
    eta="auto"
)

# 保存模型
best_lda.save(str(output_dir / f"lda_model_k{optimal_k}.model"))
dictionary.save(str(output_dir / "lda_dictionary.dict"))
corpora.MmCorpus.serialize(str(output_dir / "lda_corpus.mm"), corpus)

# ====================== 每条样本预测所属主题 ======================
def get_main_topic(bow):
    topic_dist = best_lda.get_document_topics(bow)
    return max(topic_dist, key=lambda x: x[1])[0]

df_ques["主题编号"] = [get_main_topic(bow) for bow in corpus]

# 输出每条样本+主题
df_out = df_ques[["样本序号", "question", "主题编号"]].copy()
df_out.columns = ["样本序号", "问题", "主题编号"]
df_out.to_csv(output_dir / "样本_主题分配结果.csv", index=False, encoding="utf-8-sig")

# 输出每个主题top关键词
topic_keywords = []
for tid in range(optimal_k):
    words = best_lda.show_topic(tid, topn=15)
    kw_str = "; ".join([w[0] for w in words])
    topic_keywords.append({"主题编号": tid, "核心关键词": kw_str})
pd.DataFrame(topic_keywords).to_csv(output_dir / "主题关键词汇总.csv", index=False, encoding="utf-8-sig")

# ====================== pyLDAvis交互式可视化 ======================
vis = pyLDAvis.gensim_models.prepare(best_lda, corpus, dictionary)
pyLDAvis.save_html(vis, str(output_dir / "lda_交互式可视化.html"))

print("\n" + "="*60)
print("? LDA主题建模全部完成！")
print(f"?? 输出目录：{output_dir}")
print("文件清单：")
print(" 1. LDA_主题寻优曲线.png      最优主题可视化曲线")
print(" 2. lda_model_k*.model        最优LDA模型")
print(" 3. 样本_主题分配结果.csv      每条问题归属主题")
print(" 4. 主题关键词汇总.csv         每个主题关键词")
print(" 5. lda_交互式可视化.html     浏览器打开交互式主题图")
print("="*60)