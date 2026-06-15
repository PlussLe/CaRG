"""
clear_main_dimension.py
~~~~~~~~~~~~~~~~~~~~~~~
Perform two-round LLM merge-deduplication on common_cluster_processed.json
and specific_cluster_processed.json, producing an absolutely clean and
mutually exclusive core dimension dictionary.

Workflow:
  Round 1: Split into batches of 100, call LLM in parallel -> intermediate dimension list per batch
  Round 2: Aggregate all Round-1 results and call LLM once more for a global final merge

Input:
  data/common_cluster_processed.json   -- list[str]
  data/specific_cluster_processed.json -- dict[cate, list[str]]

Output:
  data/common_cluster_main.json
      [{"standard_name": "...", "standard_definition": "..."}, ...]

  data/specific_cluster_main.json
      {
          "Food": [{"standard_name": "...", "standard_definition": "..."}, ...],
          ...
      }

Usage:
  python clear_main_dimension.py
  python clear_main_dimension.py --batch_size 100 --workers 8
  python clear_main_dimension.py --common_only
  python clear_main_dimension.py --specific_only --cate_filter Food,Hotel
"""

import argparse
import json
import logging
import os
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from openai import OpenAI

# ==================== Logging ====================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
_logger = logging.getLogger(__name__)

# ==================== API Key Pool ====================

_env_keys = [
    k.strip()
    for k in os.environ.get("AIGC_API_KEYS", "").split(",")
    if k.strip()
]

API_KEYS = _env_keys or [
]


def pick_api_key() -> str:
    return random.choice(API_KEYS)


# ==================== Configuration ====================

DEFAULT_DATA_DIR = (
    ""
)
DEFAULT_BATCH_SIZE = 100
DEFAULT_WORKERS = 3
DEFAULT_RETRIES = 20
BASE_URL = ""
MODEL = "gemini-3.1-pro-preview"

COMMON_PROCESSED = "common_cluster_processed.json"
SPECIFIC_PROCESSED = "specific_cluster_processed.json"
COMMON_ROUND1_OUTPUT = "common_cluster_main_round_1.json"
COMMON_ROUND2_OUTPUT = "common_cluster_main_round_2.json"
SPECIFIC_ROUND1_OUTPUT = "specific_cluster_main_round_1.json"
SPECIFIC_ROUND2_OUTPUT = "specific_cluster_main_round_2.json"

# ==================== Prompt ====================

SYSTEM_PROMPT = (
    "You are a world-class data architect and taxonomy expert. "
    "You excel at taking a global perspective to decouple, deduplicate, and reorganise "
    "redundant label systems, ultimately building a Golden Schema that adheres to the "
    "MECE principle (Mutually Exclusive, Collectively Exhaustive)."
)

USER_PROMPT_TEMPLATE = """\
# Background

I provide you with a set of [Representative Evaluation Dimensions]. These dimensions were
distilled as "cluster representatives" from earlier data clusters.

However, from a global perspective, this batch of representative dimensions still exhibits
severe problems: semantic overlap, hierarchical containment, and "Frankenstein" concepts
(a single dimension mixing two unrelated physical concepts).

# Task

Please perform **global deduplication, decoupling, and ultimate merging** on the input
dimensions and output an absolutely clean, mutually exclusive, and atomic core dimension
dictionary.

# ⚠️ Global Merge & Reorganisation Guidelines

1. **Deduplicate & Merge (aggressively)**:
   - If the core evaluation objective is identical (e.g. "Business Status Accuracy" vs
     "Store Information Accuracy"), force-merge them.
   - Containment handling: if A is a subset of B (e.g. "Queue Time" is a subset of
     "Fulfillment Efficiency"), absorb A into B's definition and keep the parent B.

2. **Decouple & Split Frankenstein dimensions — 🔴 CRITICALLY IMPORTANT!**:
   - If an input dimension is a "Frankenstein" (e.g. "Store Operating Status & Distance
     Convenience" conflates two completely independent variables: "operating status" and
     "distance"), **split it mercilessly**.
   - Final output must contain ZERO logical hybrids, or the downstream scoring system will break!

3. **Prevent Over-merging**:
   - Maintain atomicity. Do not force two independent important dimensions together just to
     reduce count (e.g. NEVER merge "Price-Value Ratio" with "Service Attitude" into
     "Overall Experience").

4. **Write Ultimate Definitions (Final Standardize)**:
   - Naming: strictly retain the prefix 【{prefix}】, format: "【{prefix}】 - Dimension Name".
     Names must be concise and professional.
   - Definition: highly abstract, objective, dictionary-style explanation. Use phrases like
     "evaluates whether the merchant..." or "measures the degree of...".
     Brand names, place names, and subjective emotional words are strictly forbidden.

# Output Format (strictly output JSON, no other content)

{{
  "global_analysis": "Briefly describe which overlapping concepts you found and which Frankenstein concepts you decoupled (~100 words).",
  "final_dimensions": [
    {{
      "standard_name": "【{prefix}】 - Ultimate Standard Dimension Name",
      "standard_definition": "Highly inclusive and mutually exclusive objective dictionary-style definition.",
      "merged_source_ids": [1, 5, 8]
    }}
  ],
  "discarded_ids": []
}}

⚠️ Requirement: every input ID must appear in either merged_source_ids or discarded_ids — no omissions!

# Input

Current category prefix: 【{prefix}】

Representative dimensions to deduplicate and decouple:

{candidates_json_with_ids}
"""


# ==================== Utility Functions ====================

def parse_dimension_text(text: str) -> tuple[str, str]:
    """Split a 'name: definition' formatted string into (name, definition)."""
    sep_match = re.search(r"[：:]", text)
    if sep_match:
        idx = sep_match.start()
        return text[:idx].strip(), text[idx + 1:].strip()
    return text.strip(), ""


def build_candidates_json(items: list[dict]) -> str:
    """Serialise [{id, original_name, original_definition}] list to a JSON string."""
    return json.dumps(items, ensure_ascii=False, indent=2)


def safe_extract_json(text: str) -> dict | None:
    """
    Safely extract a JSON object from model output
    (compatible with markdown code blocks, thinking tags, truncated output).
    """
    text = text.strip()
    # Remove markdown code block markers
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    # Remove thinking reasoning blocks
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

    # Try direct parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Extract outermost {...}
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass

    # When model output is truncated, try to extract already-complete elements from final_dimensions
    fd_match = re.search(r'"final_dimensions"\s*:\s*\[', text, re.DOTALL)
    if fd_match:
        array_start = fd_match.end()  # position after '['
        # Incrementally extract complete JSON objects, ignoring the last incomplete one
        depth = 1
        i = array_start
        last_complete = array_start  # position after the last complete element
        while i < len(text) and depth > 0:
            c = text[i]
            if c == '{':
                depth += 1
            elif c == '}':
                depth -= 1
                if depth == 1:  # back to array level — one complete object ended
                    last_complete = i + 1
            elif c == ']' and depth == 1:
                break
            i += 1
        if last_complete > array_start:
            # Build a valid JSON retaining only fully complete dimensions
            fragment = text[array_start:last_complete].rstrip(",").strip()
            fake_json = '{"final_dimensions": [' + fragment + '], "discarded_ids": [], "global_analysis": "(truncated)"}'
            try:
                result = json.loads(fake_json)
                _logger.warning("safe_extract_json: truncated output detected, partial complete dimensions extracted")
                return result
            except json.JSONDecodeError:
                pass

    return None


def texts_to_candidate_items(texts: list[str], id_offset: int = 1) -> list[dict]:
    """Convert a raw text list to [{id, original_name, original_definition}] format."""
    items = []
    for i, text in enumerate(texts):
        name, definition = parse_dimension_text(text)
        items.append({
            "id": id_offset + i,
            "original_name": name,
            "original_definition": definition,
        })
    return items


def dims_to_candidate_items(dims: list[dict], id_offset: int = 1) -> list[dict]:
    """Convert Round-1 output dimension list into Round-2 input candidate format."""
    items = []
    for i, d in enumerate(dims):
        items.append({
            "id": id_offset + i,
            "original_name": d.get("standard_name", ""),
            "original_definition": d.get("standard_definition", ""),
        })
    return items


# ==================== LLM Call (single batch) ====================

def call_llm_one_batch(
    prefix: str,
    candidate_items: list[dict],
    retries: int = DEFAULT_RETRIES,
    label: str = "",
) -> list[dict]:
    """
    Call LLM for a single batch of candidates and return the final_dimensions list.
    Each element retains only standard_name / standard_definition fields.
    Returns an empty list on failure.
    """
    candidates_json_str = build_candidates_json(candidate_items)
    user_content = USER_PROMPT_TEMPLATE.format(
        prefix=prefix,
        candidates_json_with_ids=candidates_json_str,
    )

    for attempt in range(1, retries + 1):
        try:
            api_key = pick_api_key()
            client = OpenAI(api_key=api_key, base_url=BASE_URL)
            response = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_content},
                ],
                temperature=0.3,
                max_tokens=16384,
            )
            raw = response.choices[0].message.content
            result = safe_extract_json(raw)
            if result and "final_dimensions" in result:
                analysis = result.get("global_analysis", "")
                if analysis:
                    _logger.info(f"    [{label}] Analysis: {analysis[:120]}")
                dims = result["final_dimensions"]
                return [
                    {
                        "standard_name": d.get("standard_name", "").strip(),
                        "standard_definition": d.get("standard_definition", "").strip(),
                    }
                    for d in dims
                    if d.get("standard_name", "").strip()
                ]
            _logger.warning(f"  [{label}] Attempt {attempt}: JSON parse failed. Raw: {raw[:300]}")
        except Exception as e:
            _logger.warning(f"  [{label}] Attempt {attempt}/{retries} failed: {e}")
            if attempt < retries:
                time.sleep(5)

    _logger.error(f"  ❌ [{label}] Completely failed, returning empty list")
    return []


# ==================== Two-Round Processing ====================

def process_two_rounds(
    prefix: str,
    texts: list[str],
    batch_size: int,
    workers: int,
    retries: int,
    round1_save_path: str = "",
) -> tuple[list[dict], list[dict]]:
    """
    Two-round processing:
      Round 1: Split texts into batches of batch_size, call LLM in parallel,
               each batch returns an intermediate dimension list.
      Round 2: Aggregate all Round-1 results and call LLM once for a global final merge.

    round1_save_path: if non-empty, write the Round-1 aggregated result to this path.
    Returns: (Round-1 aggregated dimension list, Round-2 final dimension list)
    """
    n = len(texts)
    batches = [texts[i: i + batch_size] for i in range(0, n, batch_size)]
    n_batches = len(batches)
    _logger.info(f"[{prefix}] Total {n} entries, Round 1 split into {n_batches} batches (<=={batch_size} each, parallel)")

    # ===== Round 1: parallel =====
    round1_results: list[list[dict]] = [[] for _ in range(n_batches)]

    def _round1_worker(batch_idx: int) -> tuple[int, list[dict]]:
        batch = batches[batch_idx]
        id_offset = batch_idx * batch_size + 1
        candidate_items = texts_to_candidate_items(batch, id_offset)
        label = f"{prefix} Round1 Batch {batch_idx + 1}/{n_batches}"
        result = call_llm_one_batch(prefix, candidate_items, retries, label)
        return batch_idx, result

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(_round1_worker, i): i for i in range(n_batches)}
        for future in as_completed(futures):
            batch_idx, result = future.result()
            round1_results[batch_idx] = result
            _logger.info(
                f"  [{prefix}] Round 1 Batch {batch_idx + 1}/{n_batches} done, "
                f"got {len(result)} intermediate dimensions"
            )

    # Aggregate Round-1 results (simple dedup by standard_name)
    merged_after_r1: list[dict] = []
    seen_names: set[str] = set()
    for batch_result in round1_results:
        for d in batch_result:
            name = d.get("standard_name", "")
            if name and name not in seen_names:
                merged_after_r1.append(d)
                seen_names.add(name)

    _logger.info(
        f"  [{prefix}] Round 1 aggregated total: {len(merged_after_r1)} intermediate dimensions"
    )

    # Save Round-1 result
    if round1_save_path:
        with open(round1_save_path, "w", encoding="utf-8") as f:
            json.dump(merged_after_r1, f, ensure_ascii=False, indent=2)
        _logger.info(f"  [{prefix}] Round 1 result saved: {round1_save_path}")

    # ===== Round 2: single global call =====
    if not merged_after_r1:
        _logger.warning(f"  [{prefix}] Round 1 result is empty, skipping Round 2")
        return merged_after_r1, []

    _logger.info(f"  [{prefix}] Starting Round 2 global merge...")
    candidate_items_r2 = dims_to_candidate_items(merged_after_r1, id_offset=1)
    label_r2 = f"{prefix} Round2 Global Merge ({len(candidate_items_r2)} entries)"
    _logger.info(f"  [{prefix}] {label_r2}")

    final_dims = call_llm_one_batch(prefix, candidate_items_r2, retries, label_r2)

    _logger.info(
        f"  [{prefix}] ✅ Two-round processing complete: {n} raw → "
        f"{len(merged_after_r1)} intermediate → {len(final_dims)} final dimensions"
    )
    return merged_after_r1, final_dims


# ==================== Main Flow ====================

def run(
    data_dir: str = DEFAULT_DATA_DIR,
    batch_size: int = DEFAULT_BATCH_SIZE,
    workers: int = DEFAULT_WORKERS,
    retries: int = DEFAULT_RETRIES,
    common_only: bool = False,
    specific_only: bool = False,
    cate_filter: str = "",
):
    common_processed_path = os.path.join(data_dir, COMMON_PROCESSED)
    specific_processed_path = os.path.join(data_dir, SPECIFIC_PROCESSED)
    common_r1_path = os.path.join(data_dir, COMMON_ROUND1_OUTPUT)
    common_r2_path = os.path.join(data_dir, COMMON_ROUND2_OUTPUT)
    specific_r1_path = os.path.join(data_dir, SPECIFIC_ROUND1_OUTPUT)
    specific_r2_path = os.path.join(data_dir, SPECIFIC_ROUND2_OUTPUT)

    # ========== Process common ==========
    if not specific_only:
        _logger.info("=" * 60)
        _logger.info("===== Processing common_cluster_processed.json =====")
        _logger.info("=" * 60)

        common_texts: list[str] = json.load(open(common_processed_path, encoding="utf-8"))
        _, common_r2 = process_two_rounds(
            prefix="General",
            texts=common_texts,
            batch_size=batch_size,
            workers=workers,
            retries=retries,
            round1_save_path=common_r1_path,
        )

        with open(common_r2_path, "w", encoding="utf-8") as f:
            json.dump(common_r2, f, ensure_ascii=False, indent=2)
        _logger.info(f"✅ common Round 2 result saved: {common_r2_path}  total {len(common_r2)} entries")

    # ========== Process specific ==========
    if not common_only:
        _logger.info("=" * 60)
        _logger.info("===== Processing specific_cluster_processed.json =====")
        _logger.info("=" * 60)

        specific_texts_map: dict[str, list[str]] = json.load(
            open(specific_processed_path, encoding="utf-8")
        )

        # Support processing only specified categories
        if cate_filter:
            target_cates = [c.strip() for c in cate_filter.split(",") if c.strip()]
            specific_texts_map = {
                k: v for k, v in specific_texts_map.items() if k in target_cates
            }
            _logger.info(f"  Category filter active, processing only: {list(specific_texts_map.keys())}")

        # Resume support: load existing Round-1 and Round-2 results
        if os.path.exists(specific_r1_path):
            with open(specific_r1_path, encoding="utf-8") as f:
                specific_r1: dict[str, list[dict]] = json.load(f)
        else:
            specific_r1 = {}

        if os.path.exists(specific_r2_path):
            with open(specific_r2_path, encoding="utf-8") as f:
                specific_r2: dict[str, list[dict]] = json.load(f)
            _logger.info(f"  Found existing Round 2 results. Completed categories: {list(specific_r2.keys())}")
        else:
            specific_r2 = {}

        for cate, texts in specific_texts_map.items():
            if cate in specific_r2:
                _logger.info(f"  [{cate}] Round 2 already exists, skipping")
                continue

            _logger.info(f"\n----- Processing category: [{cate}] ({len(texts)} candidates) -----")
            r1_result, r2_result = process_two_rounds(
                prefix=cate,
                texts=texts,
                batch_size=batch_size,
                workers=workers,
                retries=retries,
            )

            # Save Round 1 (append current category)
            specific_r1[cate] = r1_result
            with open(specific_r1_path, "w", encoding="utf-8") as f:
                json.dump(specific_r1, f, ensure_ascii=False, indent=2)

            # Save Round 2 (append current category, ensures resume safety)
            specific_r2[cate] = r2_result
            with open(specific_r2_path, "w", encoding="utf-8") as f:
                json.dump(specific_r2, f, ensure_ascii=False, indent=2)

            _logger.info(
                f"  [{cate}] Saved: Round 1 {len(r1_result)} entries, Round 2 {len(r2_result)} entries"
            )

        _logger.info(f"\n✅ specific Round 1 saved: {specific_r1_path}")
        _logger.info(f"✅ specific Round 2 saved: {specific_r2_path}")
        total_r2 = sum(len(v) for v in specific_r2.values())
        _logger.info(f"   categories={len(specific_r2)}  total Round-2 dimensions={total_r2}")

    # ========== Final statistics ==========
    _logger.info("\n" + "=" * 60)
    _logger.info("===== Final Statistics =====")
    if not specific_only:
        if os.path.exists(common_r1_path):
            r1: list = json.load(open(common_r1_path, encoding="utf-8"))
            _logger.info(f"  common Round 1: {len(r1)} entries  → {common_r1_path}")
        if os.path.exists(common_r2_path):
            r2: list = json.load(open(common_r2_path, encoding="utf-8"))
            _logger.info(f"  common Round 2: {len(r2)} entries  → {common_r2_path}")
    if not common_only:
        if os.path.exists(specific_r2_path):
            sf: dict = json.load(open(specific_r2_path, encoding="utf-8"))
            for cate, dims in sf.items():
                _logger.info(f"  specific/{cate} Round 2: {len(dims)} entries")


# ==================== Entry Point ====================

def main():
    parser = argparse.ArgumentParser(
        description="Dimension two-round merge-deduplication tool (Round 1 parallel batching + Round 2 global final merge)"
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default=DEFAULT_DATA_DIR,
        help="Data directory",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Number of dimensions per batch in Round 1 (default {DEFAULT_BATCH_SIZE})",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help=f"Number of concurrent threads in Round 1 (default {DEFAULT_WORKERS})",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=DEFAULT_RETRIES,
        help=f"Number of retries per batch on failure (default {DEFAULT_RETRIES})",
    )
    parser.add_argument(
        "--common_only",
        action="store_true",
        help="Process common dimensions only",
    )
    parser.add_argument(
        "--specific_only",
        action="store_true",
        help="Process specific dimensions only",
    )
    parser.add_argument(
        "--cate_filter",
        type=str,
        default="",
        help="Process only specified categories (comma-separated, e.g.: Food,Hotel); empty means process all",
    )
    args = parser.parse_args()
    run(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        workers=args.workers,
        retries=args.retries,
        common_only=args.common_only,
        specific_only=args.specific_only,
        cate_filter=args.cate_filter,
    )


if __name__ == "__main__":
    main()
