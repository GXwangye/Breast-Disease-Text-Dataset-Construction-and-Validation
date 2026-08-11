# -*- coding: utf-8 -*-
"""
Step 4: Unsupervised semantic clustering
ChineseBERT embeddings -> UMAP dimensionality reduction -> HDBSCAN clustering

Part of the breast disease text dataset construction pipeline.
Source data: Huatuo26M-Lite medical QA dataset.

Usage:
    python 04_semantic_clustering.py [--data_dir DATA_DIR] [--output_dir OUTPUT_DIR]

Note: Update BASE_DIR below or pass --data_dir to specify your data directory.
"""

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sentence_transformers import SentenceTransformer
import umap
import hdbscan
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.feature_extraction.text import TfidfVectorizer
from collections import Counter
import re
import os
import datetime
import warnings
warnings.filterwarnings('ignore')

# ==================== 配置 ====================
DATA_FILE = os.path.join(BASE_DIR, r"tokenized_output_20260724_085907\final_output\tokenized_questions_with_index.txt")
# 如果带序号的文件不存在，自动回退到纯词元文件
FALLBACK_FILE = os.path.join(BASE_DIR, r"tokenized_output_20260724_085907\final_output\tokenized_questions.txt")

OUTPUT_FOLDER = os.path.join(BASE_DIR, r"cluster_results_optimized")
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# 最优参数
OPTIMAL_UMAP = {
    'n_components': 8,
    'n_neighbors': 15,
    'min_dist': 0.05,
    'metric': 'cosine'
}

OPTIMAL_HDBSCAN = {
    'min_cluster_size': 25,
    'min_samples': 5,
    'cluster_selection_epsilon': 0.1,
    'cluster_selection_method': 'eom'
}

def set_sci_style():
    plt.rcParams['font.family'] = 'Arial'
    plt.rcParams['font.size'] = 10
    plt.rcParams['axes.linewidth'] = 1.2
    plt.rcParams['savefig.dpi'] = 600
    sns.set_palette("husl")
    sns.set_style("whitegrid")

set_sci_style()


class ChineseBERTCluster:
    def __init__(self, output_folder, device="cuda"):
        self.device = device if torch.cuda.is_available() else "cpu"
        self.output_folder = output_folder
        for folder in ['visualizations', 'tables', 'analysis']:
            os.makedirs(os.path.join(output_folder, folder), exist_ok=True)
        print(f"使用设备: {self.device}")
        
        print("加载 ChineseBERT 模型...")
        self.encoder = SentenceTransformer('WangZeJun/simbert-base-chinese', device=self.device)
        print("模型加载完成")
    
    def load_data(self, data_path):
        print(f"加载数据: {data_path}")
        # 尝试读取带序号的文件
        try:
            with open(data_path, 'r', encoding='utf-8') as f:
                lines = [line.strip() for line in f if line.strip()]
            # 检查格式：是否每行有制表符分隔
            if lines and '\t' in lines[0]:
                indices = []
                texts = []
                for line in lines:
                    parts = line.split('\t', maxsplit=1)
                    if len(parts) == 2:
                        idx, text = parts
                        indices.append(int(idx))
                        texts.append(text.strip())
                    else:
                        # 如果格式不对，回退到纯文本
                        raise ValueError("格式错误，回退到无序号模式")
                self.indices = indices
                raw_texts = texts
                print(f"成功读取带序号的数据，共 {len(raw_texts)} 条")
            else:
                raise ValueError("无制表符，回退到无序号模式")
        except Exception as e:
            print(f"读取带序号文件失败: {e}")
            # 回退到纯词元文件
            print(f"回退到纯词元文件: {FALLBACK_FILE}")
            with open(FALLBACK_FILE, 'r', encoding='utf-8') as f:
                raw_texts = [line.strip() for line in f if line.strip()]
            self.indices = list(range(1, len(raw_texts) + 1))  # 从1开始编号
            print(f"已自动生成序号（1~{len(raw_texts)}）")
        
        self.texts = []
        self.text_lengths = []
        for text in raw_texts:
            text = re.sub(r'\s+', ' ', text).strip()
            if text and len(text) >= 3:
                self.texts.append(text)
                self.text_lengths.append(len(text))
            else:
                # 如果某条文本无效，移除对应的序号
                pass  # 先构建列表，后面再对齐
        
        # 对齐索引：确保 self.indices 与 self.texts 长度一致
        if len(self.indices) != len(self.texts):
            # 重建索引：只保留有效文本的索引
            valid_indices = []
            for i, text in enumerate(raw_texts):
                text = re.sub(r'\s+', ' ', text).strip()
                if text and len(text) >= 3:
                    valid_indices.append(self.indices[i])
            self.indices = valid_indices
        
        print(f"加载完成: {len(self.texts):,} 条")
        print(f"文本长度: 平均 {np.mean(self.text_lengths):.1f} 字符")
        return self.texts
    
    def generate_embeddings(self):
        print("生成语义嵌入...")
        self.embeddings = self.encoder.encode(
            self.texts,
            batch_size=64,
            show_progress_bar=True,
            normalize_embeddings=True
        )
        print(f"嵌入维度: {self.embeddings.shape}")
        return self.embeddings
    
    def apply_clustering(self):
        print("应用最优参数聚类...")
        print(f"  UMAP: dim={OPTIMAL_UMAP['n_components']}, neighbors={OPTIMAL_UMAP['n_neighbors']}")
        print(f"  HDBSCAN: min_size={OPTIMAL_HDBSCAN['min_cluster_size']}, epsilon={OPTIMAL_HDBSCAN['cluster_selection_epsilon']}")
        
        np.random.seed(42)
        torch.manual_seed(42)
        
        # UMAP
        umap_reducer = umap.UMAP(
            n_components=OPTIMAL_UMAP['n_components'],
            n_neighbors=OPTIMAL_UMAP['n_neighbors'],
            min_dist=OPTIMAL_UMAP['min_dist'],
            metric=OPTIMAL_UMAP['metric'],
            random_state=42,
            verbose=False
        )
        self.umap_embeddings = umap_reducer.fit_transform(self.embeddings)
        print(f"  UMAP完成: {self.umap_embeddings.shape}")
        
        # HDBSCAN
        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=OPTIMAL_HDBSCAN['min_cluster_size'],
            min_samples=OPTIMAL_HDBSCAN['min_samples'],
            cluster_selection_epsilon=OPTIMAL_HDBSCAN['cluster_selection_epsilon'],
            cluster_selection_method=OPTIMAL_HDBSCAN['cluster_selection_method'],
            metric='euclidean'
        )
        self.cluster_labels = clusterer.fit_predict(self.umap_embeddings)
        
        # 2D可视化用
        umap_2d = umap.UMAP(n_components=2, n_neighbors=12, min_dist=0.01, metric='cosine', random_state=42)
        self.umap_2d = umap_2d.fit_transform(self.embeddings)
        
        n_clusters = len(set(self.cluster_labels)) - (1 if -1 in self.cluster_labels else 0)
        n_noise = np.sum(self.cluster_labels == -1)
        print(f"  聚类完成: {n_clusters} 个聚类, {n_noise} 个噪声 ({n_noise/len(self.cluster_labels)*100:.1f}%)")
        
        return self.cluster_labels
    
    def analyze_results(self):
        print("分析结果...")
        
        unique_labels, counts = np.unique(self.cluster_labels, return_counts=True)
        valid_labels = [l for l in unique_labels if l != -1]
        valid_counts = [c for l, c in zip(unique_labels, counts) if l != -1]
        
        valid_mask = self.cluster_labels != -1
        if len(set(self.cluster_labels[valid_mask])) > 1:
            silhouette = silhouette_score(self.umap_embeddings[valid_mask], self.cluster_labels[valid_mask])
            calinski = calinski_harabasz_score(self.umap_embeddings[valid_mask], self.cluster_labels[valid_mask])
            davies = davies_bouldin_score(self.umap_embeddings[valid_mask], self.cluster_labels[valid_mask])
        else:
            silhouette = calinski = davies = -1
        
        self.results = {
            'silhouette_score': silhouette,
            'calinski_harabasz_score': calinski,
            'davies_bouldin_score': davies,
            'n_clusters': len(valid_labels),
            'noise_points': np.sum(self.cluster_labels == -1),
            'noise_ratio': np.sum(self.cluster_labels == -1) / len(self.cluster_labels),
            'avg_cluster_size': np.mean(valid_counts) if valid_counts else 0,
            'std_cluster_size': np.std(valid_counts) if valid_counts else 0,
            'total_samples': len(self.cluster_labels),
        }
        
        print(f"  轮廓系数: {silhouette:.4f}")
        print(f"  聚类数量: {self.results['n_clusters']}")
        print(f"  噪声比例: {self.results['noise_ratio']:.2%}")
        
        return self.results
    
    def extract_keywords(self):
        """使用TF-IDF提取每个聚类的关键词"""
        print("提取关键词...")
        
        # 按聚类分组文本
        cluster_texts = {}
        for idx, label in enumerate(self.cluster_labels):
            if label == -1:
                continue
            if label not in cluster_texts:
                cluster_texts[label] = []
            cluster_texts[label].append(self.texts[idx])
        
        self.cluster_keywords = {}
        for label, texts in cluster_texts.items():
            if len(texts) < 3:
                continue
            
            # 用TF-IDF提取关键词
            vectorizer = TfidfVectorizer(
                max_features=30,
                ngram_range=(1, 2),
                token_pattern=r'(?u)\b\w+\b',
                stop_words=None
            )
            try:
                tfidf_matrix = vectorizer.fit_transform(texts)
                feature_names = vectorizer.get_feature_names_out()
                scores = np.array(tfidf_matrix.sum(axis=0)).flatten()
                top_idx = scores.argsort()[-10:][::-1]
                keywords = [(feature_names[i], scores[i]) for i in top_idx if scores[i] > 0]
                self.cluster_keywords[label] = keywords
            except:
                self.cluster_keywords[label] = []
        
        print(f"  提取了 {len(self.cluster_keywords)} 个聚类的关键词")
        return self.cluster_keywords
    
    def visualize(self):
        print("生成可视化...")
        
        # 1. 聚类分布散点图
        plt.figure(figsize=(14, 10))
        unique_labels = sorted(set(self.cluster_labels))
        colors = plt.cm.tab20(np.linspace(0, 1, max(len(unique_labels), 20)))
        
        for i, label in enumerate(unique_labels):
            mask = self.cluster_labels == label
            if label == -1:
                plt.scatter(self.umap_2d[mask, 0], self.umap_2d[mask, 1],
                           c='lightgray', alpha=0.3, s=8, label=f'Noise ({np.sum(mask)})')
            else:
                plt.scatter(self.umap_2d[mask, 0], self.umap_2d[mask, 1],
                           c=[colors[i % len(colors)]], alpha=0.7, s=15,
                           label=f'C{label} ({np.sum(mask)})')
        
        plt.title(f'ChineseBERT Clustering Distribution\n'
                  f'Silhouette: {self.results["silhouette_score"]:.4f} | '
                  f'Clusters: {self.results["n_clusters"]} | '
                  f'Noise: {self.results["noise_ratio"]:.1%}')
        plt.xlabel('UMAP Dimension 1')
        plt.ylabel('UMAP Dimension 2')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=7)
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_folder, 'visualizations', 'cluster_distribution.svg'), dpi=600)
        plt.savefig(os.path.join(self.output_folder, 'visualizations', 'cluster_distribution.png'), dpi=300)
        plt.close()
        
        # 2. 聚类大小分布
        sizes = [len([l for l in self.cluster_labels if l == label]) 
                 for label in set(self.cluster_labels) if label != -1]
        
        plt.figure(figsize=(10, 6))
        plt.hist(sizes, bins=20, alpha=0.7, color='steelblue', edgecolor='black')
        plt.axvline(np.mean(sizes), color='red', linestyle='--', linewidth=2,
                   label=f'Mean: {np.mean(sizes):.1f}')
        plt.axvline(np.median(sizes), color='green', linestyle='--', linewidth=2,
                   label=f'Median: {np.median(sizes):.0f}')
        plt.xlabel('Cluster Size')
        plt.ylabel('Frequency')
        plt.title('Distribution of Cluster Sizes')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_folder, 'visualizations', 'cluster_size_histogram.svg'), dpi=600)
        plt.close()
        
        print("  可视化完成")
    
    def save_results(self):
        print("保存结果...")
        
        # 1. 聚类分配表（包含原始序号）
        df = pd.DataFrame({
            'index': self.indices,                     # 原始序号
            'text': self.texts,
            'cluster': self.cluster_labels,
            'text_length': self.text_lengths,
            'umap1': self.umap_2d[:, 0],
            'umap2': self.umap_2d[:, 1]
        })
        df.to_csv(os.path.join(self.output_folder, 'tables', 'cluster_assignments.csv'),
                  index=False, encoding='utf-8-sig')
        print(f"  聚类分配表: {len(df)} 行")
        
        # 2. 聚类详情（包含每个聚类中样本的序号列表，便于追溯）
        details = []
        for label in sorted([l for l in set(self.cluster_labels) if l != -1]):
            size = np.sum(self.cluster_labels == label)
            keywords = self.cluster_keywords.get(label, [])
            keyword_str = '; '.join([f'{kw}({score:.3f})' for kw, score in keywords[:8]])
            
            # 获取该聚类所有样本的原始序号
            sample_indices = [self.indices[i] for i in range(len(self.cluster_labels)) if self.cluster_labels[i] == label]
            sample_indices_str = ', '.join(map(str, sample_indices[:10])) + ('...' if len(sample_indices) > 10 else '')
            
            # 样例文本（取前3条）
            samples = [self.texts[i] for i in range(len(self.texts)) if self.cluster_labels[i] == label][:3]
            
            details.append({
                'cluster_id': label,
                'size': size,
                'keywords': keyword_str,
                'sample_indices': sample_indices_str,
                'sample_1': samples[0] if len(samples) > 0 else '',
                'sample_2': samples[1] if len(samples) > 1 else '',
                'sample_3': samples[2] if len(samples) > 2 else ''
            })
        
        pd.DataFrame(details).to_csv(
            os.path.join(self.output_folder, 'analysis', 'cluster_details.csv'),
            index=False, encoding='utf-8-sig'
        )
        print(f"  聚类详情: {len(details)} 个")
        
        # 3. 质量指标
        pd.DataFrame([self.results]).to_csv(
            os.path.join(self.output_folder, 'analysis', 'quality_metrics.csv'),
            index=False
        )
        print("  质量指标已保存")
    
    def generate_report(self):
        print("生成报告...")
        
        report_path = os.path.join(self.output_folder, 'analysis', 'cluster_report.txt')
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("=" * 70 + "\n")
            f.write("ChineseBERT 聚类分析报告（最优参数）\n")
            f.write("=" * 70 + "\n\n")
            f.write(f"数据量: {len(self.texts):,} 条\n")
            f.write(f"聚类数: {self.results['n_clusters']}\n")
            f.write(f"轮廓系数: {self.results['silhouette_score']:.4f}\n")
            f.write(f"噪声比例: {self.results['noise_ratio']:.2%}\n")
            f.write(f"平均聚类大小: {self.results['avg_cluster_size']:.1f}\n\n")
            
            f.write("-" * 70 + "\n")
            f.write("最优参数:\n")
            f.write(f"  UMAP: dim={OPTIMAL_UMAP['n_components']}, neighbors={OPTIMAL_UMAP['n_neighbors']}\n")
            f.write(f"  HDBSCAN: min_size={OPTIMAL_HDBSCAN['min_cluster_size']}, epsilon={OPTIMAL_HDBSCAN['cluster_selection_epsilon']}\n\n")
            
            f.write("-" * 70 + "\n")
            f.write("各聚类详情（按大小排序）:\n\n")
            
            sorted_clusters = sorted(
                [l for l in set(self.cluster_labels) if l != -1],
                key=lambda x: -np.sum(self.cluster_labels == x)
            )
            
            for label in sorted_clusters:
                size = np.sum(self.cluster_labels == label)
                keywords = self.cluster_keywords.get(label, [])
                keyword_str = ', '.join([kw for kw, _ in keywords[:6]])
                
                samples = [self.texts[i] for i in range(len(self.texts)) if self.cluster_labels[i] == label][:2]
                sample_str = ' | '.join([s[:60] + '...' for s in samples])
                
                f.write(f"聚类 {label}: 大小={size}\n")
                f.write(f"  关键词: {keyword_str}\n")
                f.write(f"  样例: {sample_str}\n\n")
        
        print(f"  报告已生成: {report_path}")
    
    def run(self, data_path):
        print("=" * 70)
        print("ChineseBERT 聚类分析（最优参数）")
        print("=" * 70)
        
        self.load_data(data_path)
        self.generate_embeddings()
        self.apply_clustering()
        self.analyze_results()
        self.extract_keywords()
        self.visualize()
        self.save_results()
        self.generate_report()
        
        print("\n" + "=" * 70)
        print("聚类完成!")
        print(f"结果保存在: {self.output_folder}")
        print("=" * 70)


# ==================== 运行 ====================
if __name__ == "__main__":
    cluster = ChineseBERTCluster(OUTPUT_FOLDER)
    cluster.run(DATA_FILE)