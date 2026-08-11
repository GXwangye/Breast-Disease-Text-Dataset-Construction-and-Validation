# -*- coding: utf-8 -*-
"""
build_release.py
================
Build the public release CSV files for the Breast Disease Consultation Text
Dataset from the raw pipeline outputs in `BC_datasets/`.

All Chinese 10-class scene labels are mapped to:
  - a consolidated **5-class** English schema (primary release), and
  - the original **10-class** English schema (transparency).
A **6-class** schema appends an explicit *Noise group C* (off-topic texts
filtered by the fine-grained lexicon) to the five substantive classes.

Run from the repo root:
    python build_release.py
Outputs are written to ./data/*.csv
"""
import csv
import os
from collections import Counter

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = os.path.dirname(os.path.abspath(__file__))
BC = os.path.join(ROOT, "..", "BC_datasets")
# normalise (ROOT/../BC_datasets -> project/BC_datasets)
BC = os.path.normpath(BC)
OUT = os.path.join(ROOT, "data")
os.makedirs(OUT, exist_ok=True)

SRC_PROV = "Huatuo-26M Lite"
SRC_PROV_NOISE = "Huatuo-26M Lite (fine-lexicon off-topic)"

# ---------------------------------------------------------------------------
# Label mappings
# ---------------------------------------------------------------------------
# 5-class Chinese (new_label) -> English code
MAP_5CLASS_ZH = {
    "非乳腺医疗问题": "NBR",
    "哺乳期管理": "LAC",
    "乳腺疾病症状咨询": "SYM",
    "乳腺癌": "BC",
    "乳房美容": "COS",
}

# 10-class Chinese -> consolidated 5-class English code
MAP_10_TO_5 = {
    "非乳腺医疗问题": "NBR",
    "边界模糊": "NBR",
    "哺乳期管理": "LAC",
    "乳腺症状咨询": "SYM",
    "乳腺疾病诊断": "SYM",
    "乳腺检查解读": "SYM",
    "乳腺治疗方案": "SYM",
    "乳腺术后随访": "SYM",
    "乳腺癌专项": "BC",
    "乳房外形/美容": "COS",
}

# 10-class Chinese -> 10-class English code (transparency)
MAP_10_TO_10 = {
    "非乳腺医疗问题": "NBR",
    "哺乳期管理": "LAC",
    "乳腺症状咨询": "SYM",
    "乳腺疾病诊断": "DIA",
    "乳腺检查解读": "EXA",
    "乳腺治疗方案": "TRT",
    "乳腺术后随访": "POST",
    "乳腺癌专项": "BC",
    "乳房外形/美容": "COS",
    "边界模糊": "BDY",
}

REVIEW_TYPE = {"完全不一致": "full-disagreement", "两两一致": "two-agreement"}


def read_csv(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path, header, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def to_5(zh):
    return MAP_10_TO_5.get(zh, "NBR")


# ---------------------------------------------------------------------------
# 1. Primary 5-class release (from final_labels_6class.csv new_label)
# ---------------------------------------------------------------------------
fl6 = read_csv(os.path.join(BC, "voting_results", "final_labels_6class.csv"))
rows_5 = []
for r in fl6:
    rows_5.append([
        r["index"], r["text"],
        MAP_5CLASS_ZH.get(r["new_label"], to_5(r["new_label"])),
        r["vote_confidence"], SRC_PROV,
    ])
write_csv(os.path.join(OUT, "breast_dataset_5class.csv"),
          ["id", "text", "label", "label_confidence", "source"], rows_5)

# ---------------------------------------------------------------------------
# 2. 6-class release = 5-class rows + Noise group C (C_all.csv)
# ---------------------------------------------------------------------------
ca = read_csv(os.path.join(BC, "experiment_data", "C_all.csv"))
rows_6 = list(rows_5)
for r in ca:
    rows_6.append([f"C{r['index']}", r["text"], "Noise group C", "1.0", SRC_PROV_NOISE])
write_csv(os.path.join(OUT, "breast_dataset_6class.csv"),
          ["id", "text", "label", "label_confidence", "source"], rows_6)

# ---------------------------------------------------------------------------
# 3. 10-class transparency release (from final_labels.csv vote_label)
# ---------------------------------------------------------------------------
fl = read_csv(os.path.join(BC, "voting_results", "final_labels.csv"))
rows_10 = []
for r in fl:
    rows_10.append([
        r["index"], r["text"],
        MAP_10_TO_10.get(r["vote_label"], "NBR"),
        r["vote_confidence"], SRC_PROV, r["vote_label"],
    ])
write_csv(os.path.join(OUT, "breast_dataset_10class.csv"),
          ["id", "text", "label", "label_confidence", "source", "label_zh"], rows_10)

# ---------------------------------------------------------------------------
# 4. Train / test splits (A=breast, B=non-breast, C=noise) -> 5-class English
# ---------------------------------------------------------------------------
for name in ["A_train", "A_test", "B_train", "B_test"]:
    src = read_csv(os.path.join(BC, "experiment_data", f"{name}.csv"))
    out = [[r["text"], to_5(r["label"]), SRC_PROV] for r in src]
    write_csv(os.path.join(OUT, f"{name}.csv"),
              ["text", "label", "source"], out)

ca2 = read_csv(os.path.join(BC, "experiment_data", "C_all.csv"))
out_c = [[r["text"], "Noise group C", SRC_PROV_NOISE] for r in ca2]
write_csv(os.path.join(OUT, "C_all.csv"), ["text", "label", "source"], out_c)

# ---------------------------------------------------------------------------
# 5. llm_votes.csv (three-LLM votes + majority, mapped to 5-class)
# ---------------------------------------------------------------------------
vr = read_csv(os.path.join(BC, "voting_results", "voting_results.csv"))
rows_v = []
for r in vr:
    rows_v.append([
        r["index"], to_5(r["scene_glm4"]), to_5(r["scene_llama3"]),
        to_5(r["scene_deepseek"]), to_5(r["vote_label"]), r["vote_confidence"],
    ])
write_csv(os.path.join(OUT, "llm_votes.csv"),
          ["id", "glm4", "llama3", "deepseek", "vote_label", "vote_confidence"], rows_v)

# ---------------------------------------------------------------------------
# 6. human_review.csv (781 reviewed samples)
# ---------------------------------------------------------------------------
hr = read_csv(os.path.join(BC, "human_review_samples.csv"))
rows_h = []
for r in hr:
    # original_label = modal model label among 模型标签详情 (A / B / C)
    detail = [x.strip() for x in r.get("模型标签详情", "").split("/") if x.strip()]
    if detail:
        modal = Counter(detail).most_common(1)[0][0]
        original = to_5(modal)
    else:
        original = ""
    corrected = to_5(r.get("人工审核结果", ""))
    rtype = REVIEW_TYPE.get(r.get("consensus_type", ""), r.get("consensus_type", ""))
    rows_h.append([r["index"], original, corrected, rtype])
write_csv(os.path.join(OUT, "human_review.csv"),
          ["id", "original_label", "corrected_label", "review_type"], rows_h)

# ---------------------------------------------------------------------------
# 7. External datasets: medQA1 / cMedQA2 (human-reviewed label -> 5-class)
# ---------------------------------------------------------------------------
for name, outname in [("medqa1_voting_results.csv", "medQA1_5class.csv"),
                      ("cmedqa2_voting_results.csv", "cMedQA2_5class.csv")]:
    src = read_csv(os.path.join(BC, name))
    out = [[r["index"], r["text"], to_5(r.get("人工审核", "")), SRC_PROV] for r in src]
    write_csv(os.path.join(OUT, outname),
              ["id", "text", "label", "source"], out)

# ---------------------------------------------------------------------------
# Verification report
# ---------------------------------------------------------------------------
print("=== Build complete ===")
for fn in sorted(os.listdir(OUT)):
    p = os.path.join(OUT, fn)
    with open(p, encoding="utf-8") as f:
        n = sum(1 for _ in f) - 1
    print(f"  {fn}: {n} rows")

print("\n=== 5-class distribution (breast_dataset_5class.csv) ===")
c = Counter(r[2] for r in rows_5)
for k, v in sorted(c.items(), key=lambda x: -x[1]):
    print(f"  {k}: {v} ({v/len(rows_5)*100:.1f}%)")

print("\n=== 6-class distribution (breast_dataset_6class.csv) ===")
c = Counter(r[2] for r in rows_6)
for k, v in sorted(c.items(), key=lambda x: -x[1]):
    print(f"  {k}: {v} ({v/len(rows_6)*100:.1f}%)")
print(f"  TOTAL 6-class rows: {len(rows_6)}")
