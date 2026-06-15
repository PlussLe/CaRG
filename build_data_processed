"""
build_data_processed.py
~~~~~~~~~~~~~~~~~~~~~~~
For each query in sampled_query_ids.json, call the LLM to analyze its
most relevant dimensions from the dimension pool and output structured
"Dimension Concern Analysis" results.

Dimension candidate pools:
  - Common dimensions:  data/common_cluster_main_round_2.json  (list of {standard_name, standard_definition})
  - Category-specific:  data/specific_cluster_main_round_2.json (dict[cate, list of {standard_name, standard_definition}])

Output:
  data/concern_analysis_output.json

Usage:
    python build_data_processed.py
    python build_data_processed.py --workers 8 --max_samples 100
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

# ==================== Constant Paths ====================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

INPUT_FILE = os.path.join(DATA_DIR, "sampled_query_ids.json")
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "concern_analysis_output.json")

COMMON_POOL_FILE = os.path.join(DATA_DIR, "common_cluster_main_round_2.json")
SPECIFIC_POOL_FILE = os.path.join(DATA_DIR, "specific_cluster_main_round_2.json")

# ==================== API Key Pool ====================

_env_keys = [
    k.strip()
    for k in os.environ.get("AIGC_API_KEYS", "").split(",")
    if k.strip()
]

API_KEYS = _env_keys or [
]


def pick_api_key() -> str:
    """Randomly pick one key from the API_KEYS list."""
    return random.choice(API_KEYS)


# ==================== Prompt ====================

SYSTEM_PROMPT = """You are a senior consumer behavior analyst and business expert specializing in local lifestyle services. Your core task is to deeply analyze user search queries (Queries), select the most matching dimensions from the global dimension dictionary, and uncover the user's most genuine offline consumption pain points and information needs under each dimension."""

USER_TEMPLATE = """\
# Role
You are a senior consumer behavior analyst and business expert specializing in local lifestyle services. Facing a massive long-tail of user Queries, you need to understand the true consumption psychology, offline transaction rules, and category-specific "tacit knowledge" behind each query.
Your analysis will serve as "golden auxiliary information" to help downstream teams precisely grasp the core evaluation focus of each Query.

# Task
1. **Deep Intent Deconstruction**: Break down the Query's explicit needs, implicit needs, and consumption scenarios.
2. **Precise Dimension Selection**:
   - From the [Common Dimension Candidate Pool], strictly select the **10** dimensions most aligned with this Query's intent.
   - From the [Category-Specific Dimension Candidate Pool], strictly select the **5** dimensions most aligned with this Query's intent (select all if fewer than 5 available).
3. **Write Concern Analysis (Core!)**: For each selected dimension, combined with the specific context of the current Query, deeply analyze the user's psychological needs in this dimension, offline pitfall avoidance guide, and expectations for the specific category.

# Analysis Guidelines

[Guideline 1: Strictly Adhere to Candidate Pools]
- The selected `dimension_name` must match the name provided in the candidate pool **exactly**! No fabrication allowed.

[Guideline 2: Focus on "Information Value", Strip Out "Product Interaction" and "God's Eye View"]
- Your analysis must focus on the **[objective content and information]** users want to obtain, NOT on [App features] or [real-time physical states] that cannot be known in advance.
- Wrong examples (interaction/real-time needs): Users fear queuing and need a one-click queue number feature; users want to see map cards; users want to know if there are empty seats right now.
- Correct examples (information/decision needs): Users fear queuing and are extremely concerned about the store's regular peak-hour tips or typical queue warnings; users care about specific text navigation instructions (e.g., which floor of the mall, near which subway exit); users care about whether the store has genuine official brand authorization to avoid counterfeits.

[Guideline 3: Deep Excavation of O2O Offline "Tacit Knowledge"]
- Draw on your local lifestyle business expertise to write highly targeted pain points. For example:
  - **Entity Authentication & Error Correction**: When a Query contains misspellings, homophones, aliases, or abbreviations, users urgently want the system to correctly identify their true intent and perform intelligent correction, fearing being misled by literal matching to fake stores or irrelevant merchants.
  - **Regional Attributes & Authenticity Mindset**: When searching for regionally characteristic categories or time-honored brands, users' core concern is whether the traditional flavor, core craftsmanship, or original experience is preserved, strongly rejecting products that have been heavily adapted for other regions or industrially mass-produced.
  - **Category-Specific Transaction Rules**: For certain vertical categories (e.g., some by-weight dining, beauty salons, leisure entertainment), users often have strong defensiveness against "hidden charges", "short weight", or "over-promotion", and are extremely concerned about pricing transparency and fulfillment authenticity.

# Output Format (Strictly output JSON, no Markdown markup or extra text)
{{
  "intent_analysis": {{
    "explicit_intent": "Needs explicitly expressed in the query",
    "implicit_intent": "Deep needs inferred from the query",
    "consumption_scenario": "Inferred consumption scenario"
  }},
  "concern_analysis": {{
    "common_dimensions": [
      {{
        "dimension_name": "Must be the exact name from the candidate pool",
        "concern_reason": "[Tied to Query] In this specific context, why is the user extremely concerned about this dimension? What offline pitfalls are they afraid of? What key decision information do they expect to obtain?"
      }}
    ],
    "specific_dimensions": [
      {{
        "dimension_name": "Must be the exact name from the candidate pool",
        "concern_reason": "[Tied to Query] In this specific context, why is the user extremely concerned about this dimension? What offline pitfalls are they afraid of? What key decision information do they expect to obtain?"
      }}
    ]
  }}
}}

# Input
User Query: [{query}]
Category: [{category}]
[Common Dimension Candidate Pool]: \n{common_pool_json}
[Category-Specific Dimension Candidate Pool]: \n{specific_pool_json}"""


# ==================== Dimension Pool Loading ====================

def load_dimension_pools(
    common_pool_file: str = COMMON_POOL_FILE,
    specific_pool_file: str = SPECIFIC_POOL_FILE,
) -> tuple[list[dict], dict[str, list[dict]]]:
    """
    Load common dimension pool and category-specific dimension pool.

    Returns:
        common_pool: list of {standard_name, standard_definition}
        specific_pool: dict[cate_name, list of {standard_name, standard_definition}]
    """
    with open(common_pool_file, "r", encoding="utf-8") as f:
        common_pool: list[dict] = json.load(f)

    with open(specific_pool_file, "r", encoding="utf-8") as f:
        specific_pool: dict[str, list[dict]] = json.load(f)

    _logger.info(f"Common dimension pool loaded: {len(common_pool)} dimensions")
    _logger.info(f"Category-specific dimension pool loaded: {len(specific_pool)} categories")
    return common_pool, specific_pool


def format_pool_for_prompt(pool: list[dict]) -> str:
    """
    Format the dimension pool as a JSON string, keeping only standard_name
    and standard_definition, in a compact but readable form for the LLM.
    """
    simplified = [
        {
            "name": item.get("standard_name", ""),
            "definition": item.get("standard_definition", ""),
        }
        for item in pool
    ]
    return json.dumps(simplified, ensure_ascii=False, indent=2)


# ==================== LLM Call Wrapper ====================

class ConcernAnalyzer:
    """Call LLM to analyze dimension concerns for a query"""

    def __init__(
        self,
        base_url: str = "",
        model: str = "gemeni3.1_pro_proview",
        temperature: float = 0.6,
        max_tokens: int = 8192,
        retries: int = 20,
    ):
        self.base_url = base_url
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.retries = retries

    def analyze(
        self,
        query: str,
        category: str,
        common_pool: list[dict],
        specific_pool_for_cate: list[dict],
    ) -> dict | None:
        """
        Analyze dimension concerns for a single query.

        Args:
            query: user search query
            category: first-level category (e.g., "Food", "Hotel")
            common_pool: common dimension pool
            specific_pool_for_cate: category-specific dimension pool for current category

        Returns:
            Parsed dict, or None on failure
        """
        common_pool_json = format_pool_for_prompt(common_pool)
        specific_pool_json = format_pool_for_prompt(specific_pool_for_cate)

        user_content = USER_TEMPLATE.format(
            query=query,
            category=category,
            common_pool_json=common_pool_json,
            specific_pool_json=specific_pool_json,
        )

        for attempt in range(1, self.retries + 1):
            try:
                api_key = pick_api_key()
                client = OpenAI(api_key=api_key, base_url=self.base_url)
                response = client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_content},
                    ],
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )
                raw = response.choices[0].message.content
                result = self._safe_extract_json(raw)
                if result:
                    return result
                _logger.warning(
                    f"[Attempt {attempt}] JSON parse failed, query='{query[:30]}', raw: {raw[:200]}"
                )
            except Exception as e:
                _logger.warning(f"[Attempt {attempt}/{self.retries}] Call failed: {e}")
                if attempt < self.retries:
                    time.sleep(5)

        _logger.error(f"❌ query='{query[:30]}' totally failed, giving up")
        return None

    @staticmethod
    def _safe_extract_json(text: str) -> dict | None:
        """Safely extract JSON object from model output"""
        text = text.strip()
        # Remove possible markdown code block markers
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
        text = text.strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            # Try to extract the outermost {...} part
            match = re.search(r"\{.*\}", text, re.DOTALL)
            if match:
                try:
                    return json.loads(match.group(0))
                except json.JSONDecodeError:
                    pass
        return None


# ==================== Concurrent Processing ====================

def process_single(
    item: tuple[str, dict],
    analyzer: ConcernAnalyzer,
    common_pool: list[dict],
    specific_pool: dict[str, list[dict]],
) -> dict:
    """
    Process a single record.

    Args:
        item: (query_id, info_dict), info_dict contains keyword / first_cate / second_cate / third_cate
        analyzer: ConcernAnalyzer instance
        common_pool: common dimension pool
        specific_pool: full category-specific dimension pool

    Returns:
        Processing result dict
    """
    query_id, info = item
    keyword = info.get("keyword", "")
    first_cate = info.get("first_cate", "")

    # Get category-specific pool; use empty list if category not found
    specific_pool_for_cate: list[dict] = specific_pool.get(first_cate, [])

    result = analyzer.analyze(
        query=keyword,
        category=first_cate,
        common_pool=common_pool,
        specific_pool_for_cate=specific_pool_for_cate,
    )

    return {
        "query_id": query_id,
        "keyword": keyword,
        "first_cate": first_cate,
        "second_cate": info.get("second_cate", ""),
        "third_cate": info.get("third_cate", ""),
        "success": result is not None,
        "concern_analysis": result,
    }


# ==================== Main Pipeline ====================

def run(
    input_file: str = INPUT_FILE,
    output_file: str = OUTPUT_FILE,
    common_pool_file: str = COMMON_POOL_FILE,
    specific_pool_file: str = SPECIFIC_POOL_FILE,
    base_url: str = "",
    model: str = "gemeni-3.1-pro-preview",
    temperature: float = 0.6,
    max_tokens: int = 8192,
    workers: int = 8,
    retries: int = 3,
    max_samples: int = 0,
):
    # Load dimension pools
    common_pool, specific_pool = load_dimension_pools(common_pool_file, specific_pool_file)

    # Load input data
    _logger.info(f"Loading input data: {input_file}")
    with open(input_file, "r", encoding="utf-8") as f:
        data: dict = json.load(f)

    items = list(data.items())
    if max_samples > 0:
        items = items[:max_samples]
    _logger.info(f"Total {len(items)} records to process")

    # Load existing results (checkpoint resume support)
    # Records already saved are in flattened format (no success field); any record present is considered successful
    existing_results: dict[str, dict] = {}
    if os.path.exists(output_file):
        try:
            with open(output_file, "r", encoding="utf-8") as f:
                existing_list = json.load(f)
            for rec in existing_list:
                qid = rec.get("query_id")
                if qid:
                    # Restore flattened format back to internal processing format for merging and sorting
                    existing_results[qid] = {
                        "query_id": qid,
                        "keyword": rec.get("query", ""),
                        "first_cate": rec.get("first_cate", ""),
                        "success": True,
                        "concern_analysis": {
                            "concern_analysis": {
                                "common_dimensions": [
                                    {"dimension_name": d["dimension_name"], "concern_reason": d["concern_reason"]}
                                    for d in rec.get("common_dimensions", [])
                                ],
                                "specific_dimensions": [
                                    {"dimension_name": d["dimension_name"], "concern_reason": d["concern_reason"]}
                                    for d in rec.get("specific_dimensions", [])
                                ],
                            }
                        },
                    }
            _logger.info(f"Checkpoint resume: found {len(existing_results)} successful records, skipping")
        except Exception as e:
            _logger.warning(f"Failed to read existing results, starting from scratch: {e}")

    # Filter out already successfully processed records
    items_to_process = [
        (qid, info) for qid, info in items if qid not in existing_results
    ]
    _logger.info(f"Records to actually process: {len(items_to_process)}")

    analyzer = ConcernAnalyzer(
        base_url=base_url,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        retries=retries,
    )

    new_results: list[dict] = []
    t_start = time.time()

    with ThreadPoolExecutor(max_workers=workers) as executor:
        future_to_item = {
            executor.submit(
                process_single, item, analyzer, common_pool, specific_pool
            ): item
            for item in items_to_process
        }

        for i, future in enumerate(as_completed(future_to_item), 1):
            try:
                res = future.result()
                new_results.append(res)
            except Exception as e:
                item = future_to_item[future]
                _logger.error(f"❌ query_id={item[0]} processing error: {e}")
                new_results.append({
                    "query_id": item[0],
                    "keyword": item[1].get("keyword", ""),
                    "first_cate": item[1].get("first_cate", ""),
                    "second_cate": item[1].get("second_cate", ""),
                    "third_cate": item[1].get("third_cate", ""),
                    "success": False,
                    "concern_analysis": None,
                    "error": str(e),
                })

            if i % 50 == 0 or i == len(items_to_process):
                elapsed = time.time() - t_start
                success_count = sum(1 for r in new_results if r.get("success"))
                _logger.info(
                    f"Progress: {i}/{len(items_to_process)} | Success: {success_count} | Elapsed: {elapsed:.1f}s"
                )

                # Intermediate save every 50 records (checkpoint support)
                _save_results(
                    output_file,
                    list(existing_results.values()) + new_results,
                    items,
                )

    # Final save: sort by original input order
    all_results = list(existing_results.values()) + new_results
    _save_results(output_file, all_results, items)

    total_elapsed = time.time() - t_start
    success_count = sum(1 for r in all_results if r.get("success"))
    _logger.info(
        f"✅ Done! Total: {len(all_results)} | Success: {success_count} | "
        f"Failed: {len(all_results) - success_count} | Elapsed: {total_elapsed:.1f}s"
    )
    _logger.info(f"Results saved to: {output_file}")


def _flatten_record(record: dict) -> dict:
    """
    Flatten a single processing result into the final save format:
    {
        "query_id": ...,
        "query": ...,
        "first_cate": ...,
        "common_dimensions": [
            {"dimension_name": "...", "concern_reason": "..."},
            ...
        ],
        "specific_dimensions": [
            {"dimension_name": "...", "concern_reason": "..."},
            ...
        ]
    }
    """
    concern = record.get("concern_analysis") or {}
    # Compatible with both direct common_dimensions and nested concern_analysis structure
    concern_analysis = concern.get("concern_analysis", concern)

    common_dims = []
    for dim in concern_analysis.get("common_dimensions", []):
        common_dims.append({
            "dimension_name": dim.get("dimension_name", ""),
            "concern_reason": dim.get("concern_reason", ""),
        })

    specific_dims = []
    for dim in concern_analysis.get("specific_dimensions", []):
        specific_dims.append({
            "dimension_name": dim.get("dimension_name", ""),
            "concern_reason": dim.get("concern_reason", ""),
        })

    return {
        "query_id": record.get("query_id", ""),
        "query": record.get("keyword", ""),
        "first_cate": record.get("first_cate", ""),
        "common_dimensions": common_dims,
        "specific_dimensions": specific_dims,
    }


def _save_results(output_file: str, results: list[dict], original_items: list[tuple]) -> None:
    """
    Sort results by original input order, flatten to a clean format, and save to file.
    Each record format:
    {
        "query_id": ...,
        "query": ...,
        "first_cate": ...,
        "common_dimensions": [{"dimension_name": ..., "concern_reason": ...}, ...],
        "specific_dimensions": [{"dimension_name": ..., "concern_reason": ...}, ...]
    }
    """
    # Sort by original order
    order_map = {qid: idx for idx, (qid, _) in enumerate(original_items)}
    sorted_results = sorted(
        results,
        key=lambda r: order_map.get(r.get("query_id", ""), float("inf")),
    )
    # Only save successful records in flattened format
    flattened = [
        _flatten_record(r)
        for r in sorted_results
        if r.get("success")
    ]
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(flattened, f, ensure_ascii=False, indent=2)


# ==================== Main Entry ====================

def main():
    parser = argparse.ArgumentParser(description="Query Dimension Concern Analyzer")
    parser.add_argument(
        "--input",
        type=str,
        default=INPUT_FILE,
        help="Input JSON file (sampled_query_ids.json format)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=OUTPUT_FILE,
        help="Output JSON file path",
    )
    parser.add_argument(
        "--common_pool",
        type=str,
        default=COMMON_POOL_FILE,
        help="Common dimension pool file path",
    )
    parser.add_argument(
        "--specific_pool",
        type=str,
        default=SPECIFIC_POOL_FILE,
        help="Category-specific dimension pool file path",
    )
    parser.add_argument(
        "--api_key",
        type=str,
        default=None,
        help="(Optional) Specify a single API Key; if not provided, randomly selected from API_KEYS list",
    )
    parser.add_argument(
        "--base_url",
        type=str,
        default="",
        help="API Base URL",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gemini-3.1-pro-preview",
        help="Model name",
    )
    parser.add_argument("--temperature", type=float, default=0.6, help="Temperature parameter")
    parser.add_argument("--max_tokens", type=int, default=8192, help="Maximum token count")
    parser.add_argument("--workers", type=int, default=8, help="Number of concurrent threads")
    parser.add_argument("--retries", type=int, default=20, help="Retry count on failure")
    parser.add_argument(
        "--max_samples",
        type=int,
        default=200,
        help="Maximum number of records to process (0 means all)",
    )

    args = parser.parse_args()

    # If a single key is passed via command line, override the API_KEYS list
    if args.api_key:
        global API_KEYS
        API_KEYS = [args.api_key]

    run(
        input_file=args.input,
        output_file=args.output,
        common_pool_file=args.common_pool,
        specific_pool_file=args.specific_pool,
        base_url=args.base_url,
        model=args.model,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        workers=args.workers,
        retries=args.retries,
        max_samples=args.max_samples,
    )


if __name__ == "__main__":
    main()
