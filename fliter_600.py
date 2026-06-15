"""
600-sample stratified subset sampling
"""

import json
import os
import random
import argparse
from collections import defaultdict
from datetime import datetime

# ── Path configuration ─────────────────────────────────────────────────────────
DATA_DIR   = ""
OUTPUT_DIR = ""

ALL_QUERY_PATH  = os.path.join(DATA_DIR, "sampled_query_ids.json")   # Full set (3177 entries)
SAMPLE_600_PATH = os.path.join(DATA_DIR, "sampled_querys_600.json")  # Sampling result

# Models to process (detail JSON prefix)
MODELS = [
]

DETAIL_SUFFIX = ""

# Random seed for sampling (fixed for reproducibility)
RANDOM_SEED = 42
TARGET      = 600

# ── Dimension configuration ────────────────────────────────────────────────────
score_dims = ["intent_depth", "actionability", "mece_structure", "total_score"]
dim_labels = {
    "intent_depth":    "Intent Depth",
    "actionability":   "Actionability",
    "mece_structure":  "MECE Structure",
    "total_score":     "Total Score",
}


# ══════════════════════════════════════════════════════════════════════════════
# Step 1: Stratified sampling of 600 entries
# ══════════════════════════════════════════════════════════════════════════════
def step1_sample():
    """
    Stratified sample 600 entries from the full sampled_query_ids.json
    according to the proportion of each first_cate category.
    Result is saved to sampled_querys_600.json.
    Random seed: RANDOM_SEED=42
    """
    random.seed(RANDOM_SEED)

    with open(ALL_QUERY_PATH, encoding="utf-8") as f:
        data = json.load(f)
    total = len(data)
    print(f"[Step1] Total entries: {total}")

    # Group by first_cate
    groups = defaultdict(dict)
    for k, v in data.items():
        groups[v["first_cate"]][k] = v

    cat_counts    = {cat: len(items) for cat, items in groups.items()}
    total_items   = sum(cat_counts.values())

    # Proportional allocation (floor + remainder goes to categories with largest fractional part)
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

    print(f"[Step1] Allocation result (total {sum(allocations.values())} entries):")
    for cat, n in sorted(allocations.items(), key=lambda x: -x[1]):
        print(f"         {cat}: {n}/{cat_counts[cat]}")

    # Stratified random sampling
    sampled = {}
    for cat, n in allocations.items():
        keys   = list(groups[cat].keys())
        chosen = random.sample(keys, min(n, len(keys)))
        for k in chosen:
            sampled[k] = groups[cat][k]

    print(f"[Step1] Actual sampled count: {len(sampled)}")
    with open(SAMPLE_600_PATH, "w", encoding="utf-8") as f:
        json.dump(sampled, f, ensure_ascii=False, indent=2)
    print(f"[Step1] Saved: {SAMPLE_600_PATH}\n")



# ══════════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="600-sample stratified subset sampling & model result filtering")
    parser.add_argument("--step1", action="store_true", help="Run Step 1 only (sampling)")
    args = parser.parse_args()

    run_all = not args.step1

    if args.step1 or run_all:
        step1_sample()
