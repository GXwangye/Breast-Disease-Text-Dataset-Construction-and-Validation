# -*- coding: utf-8 -*-
"""
Step 2: Chinese tokenization with enhanced stopword filtering
Uses jieba with medical dictionary, filters stopwords/numbers/units

Part of the breast disease text dataset construction pipeline.
Source data: Huatuo26M-Lite medical QA dataset.

Usage:
    python 02_tokenization.py [--data_dir DATA_DIR] [--output_dir OUTPUT_DIR]

Note: Update BASE_DIR below or pass --data_dir to specify your data directory.
"""

import os
import jieba
import re
import datetime
import pandas as pd
from collections import Counter

# ==================== 配置 ====================
DATA_FILE = os.path.join(BASE_DIR, r"乳腺粗语料提取结果\train_questions_only.txt")
MEDICAL_DICT = os.path.join(BASE_DIR, r"medical_terms_dict.txt")
STOPWORDS_FILE = os.path.join(BASE_DIR, r"custom_stopwords.txt")
OUTPUT_FOLDER = os.path.join(BASE_DIR, r"tokenized_output")

os.makedirs(OUTPUT_FOLDER, exist_ok=True)


class EnhancedStopwordTokenizer:
    """增强版停用词分词器"""

    def __init__(self, output_folder):
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_folder = f"{output_folder}_{timestamp}"
        self.create_folder_structure()
        self.questions = []
        self.stopwords = set()

        # 数字和单位过滤模式
        self.number_unit_patterns = [
            r'^\d+$', r'^\d+cm$', r'^\d+mm$', r'^\d+m$',
            r'^\d+kg$', r'^\d+g$', r'^\d+ml$', r'^\d+l$',
            r'^\d+°c$', r'^\d+℃$', r'^\d+\.\d+$', r'^\d+-\d+$',
            r'^[a-z]{1,5}$',
        ]

    def create_folder_structure(self):
        folders = [
            'original_data', 'stopword_lists', 'tokenized_results',
            'high_frequency_words', 'statistical_tables', 'visualization',
            'final_output', 'filtered_patterns'
        ]
        for folder in folders:
            path = os.path.join(self.output_folder, folder)
            os.makedirs(path, exist_ok=True)
        print(f"创建输出文件夹: {self.output_folder}")

    def is_number_or_unit(self, word):
        for pattern in self.number_unit_patterns:
            if re.match(pattern, word.lower()):
                return True
        return False

    def load_stopwords_from_file(self, file_path):
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                stopwords = [line.strip() for line in f if line.strip()]
            stopwords = [word for word in stopwords if word and not word.startswith('#')]
            print(f"成功加载 {len(stopwords)} 个停用词")
            return set(stopwords)
        except Exception as e:
            print(f"停用词表加载失败: {e}")
            return set()

    def load_data(self, file_path):
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                self.questions = [line.strip() for line in f if line.strip()]
            print(f"成功加载 {len(self.questions):,} 个问题")

            # 保存原始数据
            original_path = os.path.join(self.output_folder, 'original_data', 'original_questions.txt')
            with open(original_path, 'w', encoding='utf-8') as f:
                for idx, q in enumerate(self.questions, start=1):
                    f.write(f"{idx}\t{q}\n")

            return True
        except Exception as e:
            print(f"数据加载失败: {e}")
            return False

    def setup_medical_dictionary(self, dict_path):
        if dict_path and os.path.exists(dict_path):
            try:
                jieba.load_userdict(dict_path)
                print(f"医学词典已加载: {dict_path}")
                return True
            except Exception as e:
                print(f"医学词典加载失败: {e}")
                return False
        else:
            print("未使用医学词典")
            return False

    def set_stopwords(self, stopwords):
        self.stopwords = set(stopwords)
        print(f"停用词表设置完成，共 {len(self.stopwords)} 个词")

        stopword_path = os.path.join(self.output_folder, 'stopword_lists', 'custom_stopwords.txt')
        with open(stopword_path, 'w', encoding='utf-8') as f:
            for word in sorted(self.stopwords):
                f.write(word + '\n')
        print(f"停用词表已保存: {stopword_path}")

    def clean_text(self, text):
        clean_text = re.sub(r'<[^>]+>', '', text)
        clean_text = re.sub(r'[^\w\u4e00-\u9fff，。！？、：；]', ' ', clean_text)
        clean_text = re.sub(r'\s+', ' ', clean_text).strip()
        return clean_text

    def tokenize_with_enhanced_filtering(self):
        print("使用增强过滤进行分词...")

        tokenized_questions = []
        detailed_results = []
        filtered_patterns = []
        stats = {
            'total_original_tokens': 0,
            'total_filtered_tokens': 0,
            'removed_tokens_count': 0,
            'removed_by_stopwords': 0,
            'removed_by_numbers': 0,
            'removed_by_other': 0,
            'question_lengths': [],
        }

        for idx, question in enumerate(self.questions, start=1):  # 从1开始编号
            clean_text = self.clean_text(question)
            words = jieba.lcut(clean_text)

            stats['total_original_tokens'] += len(words)

            filtered_words = []
            removed_words = []
            for word in words:
                if (word not in self.stopwords and
                    len(word) > 1 and
                    not word.isdigit() and
                    not word.isspace() and
                    not self.is_number_or_unit(word)):
                    filtered_words.append(word)
                else:
                    removed_words.append(word)
                    if word in self.stopwords:
                        stats['removed_by_stopwords'] += 1
                    elif self.is_number_or_unit(word):
                        stats['removed_by_numbers'] += 1
                        if word not in filtered_patterns:
                            filtered_patterns.append(word)
                    else:
                        stats['removed_by_other'] += 1

            stats['total_filtered_tokens'] += len(filtered_words)
            stats['question_lengths'].append(len(filtered_words))

            tokenized_text = ' '.join(filtered_words)
            tokenized_questions.append(tokenized_text)

            detailed_results.append({
                'index': idx,                         # 新增序号
                'original_question': question,
                'cleaned_question': clean_text,
                'all_tokens': ' '.join(words),
                'filtered_tokens': tokenized_text,
                'removed_tokens': ' '.join(removed_words),
                'original_token_count': len(words),
                'filtered_token_count': len(filtered_words),
                'removed_token_count': len(removed_words)
            })

            if (idx) % 10000 == 0:
                print(f"已处理 {idx:,} 个问题")

        stats['removed_tokens_count'] = len([w for r in detailed_results for w in r['removed_tokens'].split() if w])
        stats['removed_ratio'] = 1 - (stats['total_filtered_tokens'] / stats['total_original_tokens']) if stats['total_original_tokens'] > 0 else 0
        stats['avg_question_length'] = sum(stats['question_lengths']) / len(stats['question_lengths']) if stats['question_lengths'] else 0

        # 保存被过滤的模式
        patterns_path = os.path.join(self.output_folder, 'filtered_patterns', 'removed_patterns.txt')
        with open(patterns_path, 'w', encoding='utf-8') as f:
            f.write("被过滤的数字和单位模式\n")
            f.write("=" * 50 + "\n\n")
            for pattern in sorted(filtered_patterns):
                f.write(f"{pattern}\n")

        print("分词完成")
        print(f"移除比例: {stats['removed_ratio']:.1%}")
        print(f"平均问题长度: {stats['avg_question_length']:.1f} 词")

        return tokenized_questions, stats, detailed_results

    def save_tokenized_results(self, detailed_results):
        print("保存分词结果...")

        # 保存带序号的词元文件（每行：序号\t词元）
        tokenized_with_index_path = os.path.join(self.output_folder, 'final_output', 'tokenized_questions_with_index.txt')
        with open(tokenized_with_index_path, 'w', encoding='utf-8') as f:
            for result in detailed_results:
                if result['filtered_tokens'].strip():
                    f.write(f"{result['index']}\t{result['filtered_tokens']}\n")

        print(f"带序号词元文件已保存: {tokenized_with_index_path}")

        # 保留原来的纯词元文件（不带序号，供聚类等直接使用）
        tokenized_path = os.path.join(self.output_folder, 'final_output', 'tokenized_questions.txt')
        with open(tokenized_path, 'w', encoding='utf-8') as f:
            for result in detailed_results:
                if result['filtered_tokens'].strip():
                    f.write(result['filtered_tokens'] + '\n')

        print(f"纯词元文件已保存: {tokenized_path}")

        # 保存详细CSV（包含所有字段）
        df = pd.DataFrame(detailed_results)
        csv_path = os.path.join(self.output_folder, 'tokenized_results', 'detailed_results.csv')
        df.to_csv(csv_path, index=False, encoding='utf-8-sig')
        print(f"详细结果CSV已保存: {csv_path}")

        return tokenized_path

    def output_statistics(self, stats):
        print("生成统计信息...")

        stats_path = os.path.join(self.output_folder, 'statistical_tables', 'statistics.txt')
        with open(stats_path, 'w', encoding='utf-8') as f:
            f.write("=" * 60 + "\n")
            f.write("增强版停用词分词统计\n")
            f.write("=" * 60 + "\n\n")
            f.write(f"总问题数: {len(self.questions):,}\n")
            f.write(f"总原始词数: {stats['total_original_tokens']:,}\n")
            f.write(f"总过滤后词数: {stats['total_filtered_tokens']:,}\n")
            f.write(f"总移除词数: {stats['removed_tokens_count']:,}\n")
            f.write(f"移除比例: {stats['removed_ratio']:.2%}\n")
            f.write(f"平均问题长度(过滤后): {stats['avg_question_length']:.2f} 词\n")
            f.write(f"\n移除原因:\n")
            f.write(f"  停用词: {stats['removed_by_stopwords']:,}\n")
            f.write(f"  数字/单位: {stats['removed_by_numbers']:,}\n")
            f.write(f"  其他: {stats['removed_by_other']:,}\n")

        print(f"统计信息已保存: {stats_path}")

    def run(self, data_path, stopwords_path, medical_dict_path=None):
        print("=" * 60)
        print("增强版停用词分词器")
        print("=" * 60)

        if not self.load_data(data_path):
            return None

        if medical_dict_path:
            self.setup_medical_dictionary(medical_dict_path)

        stopwords = self.load_stopwords_from_file(stopwords_path)
        if not stopwords:
            print("警告: 停用词表加载失败，使用空停用词表")
        self.set_stopwords(stopwords)

        tokenized_questions, stats, detailed_results = self.tokenize_with_enhanced_filtering()

        tokenized_path = self.save_tokenized_results(detailed_results)
        self.output_statistics(stats)

        print("=" * 60)
        print("分词完成!")
        print(f"纯词元文件: {tokenized_path}")
        print(f"带序号词元文件: {self.output_folder}/final_output/tokenized_questions_with_index.txt")
        print(f"详细CSV: {self.output_folder}/tokenized_results/detailed_results.csv")
        print(f"结果保存在: {self.output_folder}")

        return tokenized_questions, stats


# ==================== 运行 ====================
if __name__ == "__main__":
    tokenizer = EnhancedStopwordTokenizer(OUTPUT_FOLDER)
    tokenized_questions, stats = tokenizer.run(DATA_FILE, STOPWORDS_FILE, MEDICAL_DICT)

    if tokenized_questions:
        print(f"\n? 处理完成！共 {len(tokenized_questions)} 条词元文本")
        print(f"?? 输出目录: {tokenizer.output_folder}")
        print(f"?? 纯词元文件: {tokenizer.output_folder}/final_output/tokenized_questions.txt")
        print(f"?? 带序号词元文件: {tokenizer.output_folder}/final_output/tokenized_questions_with_index.txt")