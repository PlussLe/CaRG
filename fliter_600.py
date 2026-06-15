"""
600 条子集采样 
"""

import json
import os
import random
import argparse
from collections import defaultdict
from datetime import datetime

# ── 路径配置 ──────────────────────────────────────────────────────────────────
DATA_DIR   = ""
OUTPUT_DIR = ""

ALL_QUERY_PATH  = os.path.join(DATA_DIR, "sampled_query_ids.json")   # 全量 3177 条
SAMPLE_600_PATH = os.path.join(DATA_DIR, "sampled_querys_600.json")  # 采样结果

# 待处理的模型（detail json 前缀）
MODELS = [
]

DETAIL_SUFFIX = ""

# 采样随机种子（固定保证可复现）
RANDOM_SEED = 42
TARGET      = 600

# ── 维度配置 ──────────────────────────────────────────────────────────────────
score_dims = ["intent_depth", "actionability", "mece_structure", "total_score"]
dim_labels = {
    "intent_depth":    "意图穿透力 (Intent Depth)",
    "actionability":   "判分实操性 (Actionability)",
    "mece_structure":  "维度正交性 (MECE Structure)",
    "total_score":     "综合总分 (Total Score)",
}


# ══════════════════════════════════════════════════════════════════════════════
# Step 1: 分层采样 600 条
# ══════════════════════════════════════════════════════════════════════════════
def step1_sample():
    """
    从全量 sampled_query_ids.json 中按 first_cate 比例分层采样 600 条，
    保存到 sampled_querys_600.json。
    随机种子: RANDOM_SEED=42
    """
    random.seed(RANDOM_SEED)

    with open(ALL_QUERY_PATH, encoding="utf-8") as f:
        data = json.load(f)
    total = len(data)
    print(f"[Step1] 全量条数: {total}")

    # 按 first_cate 分组
    groups = defaultdict(dict)
    for k, v in data.items():
        groups[v["first_cate"]][k] = v

    cat_counts    = {cat: len(items) for cat, items in groups.items()}
    total_items   = sum(cat_counts.values())

    # 按比例分配名额（floor + 余数补给小数部分最大的分类）
    allocations = {cat: int(TARGET * cnt / total_items) for cat, cnt in cat_counts.items()}
    allocated   = sum(allocations.values())
    remainder   = TARGET - allocated
    remainders  = sorted(
        cat_counts.items(),
        key=lambda x: (TARGET * x[1] / total_items) - int(TARGET * x[1] / total_items),
        reverse=True,
    )
    for cat, _ in remainders[:remainder]:
        allocations[cat] += 1

    print(f"[Step1] 分配结果（共 {sum(allocations.values())} 条）:")
    for cat, n in sorted(allocations.items(), key=lambda x: -x[1]):
        print(f"         {cat}: {n}/{cat_counts[cat]}")

    # 分层随机采样
    sampled = {}
    for cat, n in allocations.items():
        keys   = list(groups[cat].keys())
        chosen = random.sample(keys, min(n, len(keys)))
        for k in chosen:
            sampled[k] = groups[cat][k]

    print(f"[Step1] 实际采样总数: {len(sampled)}")
    with open(SAMPLE_600_PATH, "w", encoding="utf-8") as f:
        json.dump(sampled, f, ensure_ascii=False, indent=2)
    print(f"[Step1] 已保存: {SAMPLE_600_PATH}\n")



# ══════════════════════════════════════════════════════════════════════════════
# 入口
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="600 条子集采样 & 各模型结果筛选")
    parser.add_argument("--step1", action="store_true", help="仅执行 Step1（采样）")
    args = parser.parse_args()

    run_all = not args.step1 and not args.step2

    if args.step1 or run_all:
        step1_sample()
