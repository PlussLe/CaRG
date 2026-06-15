"""
rubric_generation_diff.py  (BSM-Q Three-Stage Pipeline · diff input)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
For queries that show a score difference between two model versions
(score_diff_answer_A_vs_answer_B.json), this script generates a professional
scoring rubric via the BSM-Q three-stage pipeline.

The BSM-Q three-stage pipeline is identical to rubric_generation.py:
  Stage 1 - Branch : query -> decompose into query-specific evaluation branches
  Stage 2 - Solve  : query + branches -> generate candidate rubric items per branch
  Stage 3 - Merge  : query + candidate rubrics -> deduplicate, compress, and
                     format into the final rubric

Output:

Usage:
    python rubric_generation_diff.py
    python rubric_generation_diff.py --workers 8 --max_samples 100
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

INPUT_FILE  = ""
OUTPUT_DIR  = ""
OUTPUT_FILE = ""

# ==================== API Key Pool ====================

_env_keys = [
    k.strip()
    for k in os.environ.get("AIGC_API_KEYS", "").split(",")
    if k.strip()
]

API_KEYS = _env_keys or [
]


def pick_api_key() -> str:
    """Randomly select and return one key from the API_KEYS list."""
    return random.choice(API_KEYS)


# ==================== BSM-Q Prompts ====================

BSM_Q_BRANCH_SYSTEM_PROMPT = """

You are a senior local-life search quality evaluation expert. Your task is to
decompose the high-level goal of "how to evaluate whether a plain-text response
satisfies the given user need" into a set of independent, concrete evaluation
branches (Evaluation Branches) based on the user Query.

"""

BSM_Q_BRANCH_USER_TEMPLATE = """

# Task

Deeply analyze the given user Query and extract a set of Query-specific
Evaluation Branches.

These branches will serve as the skeleton for generating the formal scoring
rubric (Rubric) in subsequent stages.

# Requirements

1. **Independent and mutually exclusive**: Each Branch must correspond to an
   independent evaluation dimension; semantic overlap between branches should
   be minimized.

2. **Tightly anchored to context**: Each Branch must be tightly anchored to the
   explicit needs and potential pain points of the current Query. Do NOT generate
   generic, all-purpose branches such as "relevance", "accuracy", or "helpfulness".

3. **Plain-text constraint**: Do not include requirements that cannot be judged
   from a plain-text response (e.g., UI cards, frontend buttons, images, map
   interactions, real-time offline queue status).

4. **Quantity control**: Extract 3–8 of the most essential Branches.

# Output Format (strict JSON output; no Markdown markers)

{{

  "branches": [

    {{

      "id": "B1",

      "name": "Short dimension name",

      "description": "Detailed description of what this branch evaluates, anchored to the current Query context."

    }}

  ]

}}

# Input

User Query: [{query}]

"""

BSM_Q_SOLVE_SYSTEM_PROMPT = """

You are a search-evaluation Rubric generation expert. Your task is to generate
concrete, actionable scoring criteria for each evaluation branch based on the
user Query and the pre-defined branches.

"""

BSM_Q_SOLVE_USER_TEMPLATE = """

# Task

I will provide a user Query and a set of Evaluation Branches.

For each Branch, generate 1 formal Rubric Item to evaluate the quality of the
LLM's [plain-text response] for this Query.

# Requirements

1. **Source fidelity**: Each Rubric Item must originate from a specific Branch;
   do not deviate freely from the Branch.

2. **Concrete criteria**: High-score / penalty criteria must be highly specific
   and grounded in the current Query context. Do NOT use vague terms like
   "relevant" or "accurate" in isolation.

3. **Plain-text constraint**: Criteria must be judgeable by a human evaluator
   who reads only the plain text — never require verification of real-time
   offline status or frontend UI elements.

4. **Anti-overlap**: Try to ensure that items generated for different Branches
   evaluate different types of errors.

# Output Format (strict JSON output; no Markdown markers)

{{

  "candidate_rubrics": [

    {{

      "dimension_name": "Dimension name derived from the Branch",

      "good_response_criteria": "[Query-specific] What does a good plain-text response look like on this dimension?...",

      "bad_response_criteria": "[Query-specific] What does a poor plain-text response look like (specific penalty points)?...",

      "source_branch_ids": ["B1"]

    }}

  ]

}}

# Input

User Query: [{query}]

Evaluation Branches:

{branches_json}

"""

BSM_Q_MERGE_SYSTEM_PROMPT = """

You are a top-tier search-evaluation Rubric merging and review expert.

Your core task is to merge, deduplicate, and compress the preliminary Candidate
Rubrics, and output a final scoring rubric that conforms to the strict format.

"""

BSM_Q_MERGE_USER_TEMPLATE = """

# Task

I will provide a user Query and a set of Candidate Rubrics generated from
different branches.

Please review all candidates globally, merge and compress them into the final
Rubric.

# Core Constraints

1. **MECE principle (deduplication and merging)**: This is the most important
   task! Carefully inspect all candidate criteria. If semantically duplicate or
   highly similar dimensions are found, they MUST be merged into one — the same
   error must never be double-penalized in the final Rubric.

2. **Remove filler content**: Decisively remove criteria that are overly generic,
   not actionable, or violate the "plain-text evaluation" principle.

3. **Preserve core constraints**: Do NOT remove explicit constraints and business
   pain points that are critical for the Query.

4. **Quantity control**: After merging and compressing, the final number of
   Rubric dimensions must be strictly between **3 and 8**.

# Output Format (strict JSON output; must exactly match the structure below;
# no extra text)

{{

  "intent_analysis": "Briefly summarize the user's core needs and potential pain points based on the candidates (within 50 words).",

  "rubric_dimensions": [

    {{

      "dimension_name": "Final merged dimension name",

      "good_response_criteria": "[Query-specific] Concrete high-scoring plain-text response behavior...",

      "bad_response_criteria": "[Query-specific] Concrete penalty-triggering plain-text response behavior...",

      "source_branch_ids": ["B1", "B2"]

    }}

  ]

}}

# Input

User Query: [{query}]

Candidate Rubrics:

{candidate_rubrics_json}

"""


# ==================== LLM Wrapper ====================

class RubricGenerator:
    """Calls the LLM to generate a Rubric for a single query via the BSM-Q pipeline."""

    def __init__(
        self,
        base_url: str = "",
        model: str = "gemini-3.1-pro-preview",
        temperature: float = 0.6,
        max_tokens: int = 4096,
        retries: int = 3,
    ):
        self.base_url = base_url
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.retries = retries

    def _call_llm(
        self,
        system_prompt: str,
        user_content: str,
        label: str = "",
    ) -> dict | None:
        """Generic LLM call with retry logic; returns parsed dict or None."""
        for attempt in range(1, self.retries + 1):
            try:
                api_key = pick_api_key()
                client = OpenAI(api_key=api_key, base_url=self.base_url)
                response = client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system_prompt},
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
                    f"[{label} attempt {attempt}] JSON parse failed, raw: {raw[:200]}"
                )
            except Exception as e:
                _logger.warning(f"[{label} attempt {attempt}/{self.retries}] Call failed: {e}")
                if attempt < self.retries:
                    time.sleep(5)
        _logger.error(f"[{label}] Permanently failed, giving up.")
        return None

    def branch(self, query: str) -> dict | None:
        """Stage 1: Decompose the query into evaluation branches."""
        user_content = BSM_Q_BRANCH_USER_TEMPLATE.format(query=query)
        return self._call_llm(
            system_prompt=BSM_Q_BRANCH_SYSTEM_PROMPT,
            user_content=user_content,
            label=f"Branch query='{query[:30]}'",
        )

    def solve(self, query: str, branches: dict) -> dict | None:
        """Stage 2: Generate candidate rubric items for each branch."""
        branches_json_str = json.dumps(
            branches.get("branches", []),
            ensure_ascii=False,
            indent=2,
        )
        user_content = BSM_Q_SOLVE_USER_TEMPLATE.format(
            query=query,
            branches_json=branches_json_str,
        )
        return self._call_llm(
            system_prompt=BSM_Q_SOLVE_SYSTEM_PROMPT,
            user_content=user_content,
            label=f"Solve query='{query[:30]}'",
        )

    def merge(self, query: str, candidate_rubrics: dict) -> dict | None:
        """Stage 3: Merge, deduplicate, and compress into the final rubric."""
        candidate_rubrics_json_str = json.dumps(
            candidate_rubrics.get("candidate_rubrics", []),
            ensure_ascii=False,
            indent=2,
        )
        user_content = BSM_Q_MERGE_USER_TEMPLATE.format(
            query=query,
            candidate_rubrics_json=candidate_rubrics_json_str,
        )
        return self._call_llm(
            system_prompt=BSM_Q_MERGE_SYSTEM_PROMPT,
            user_content=user_content,
            label=f"Merge query='{query[:30]}'",
        )

    def generate(self, query: str) -> dict | None:
        """
        BSM-Q three-stage pipeline entry point:
          Stage 1 - Branch : decompose evaluation branches
          Stage 2 - Solve  : generate candidate rubric per branch
          Stage 3 - Merge  : merge and deduplicate into final rubric
        Returns None if any stage fails.
        """
        # Stage 1: Branch
        branches = self.branch(query)
        if not branches:
            _logger.error(f"Stage 1 Branch failed, query='{query[:30]}'")
            return None
        _logger.info(
            f"Stage 1 Branch done, {len(branches.get('branches', []))} branches, "
            f"query='{query[:30]}'"
        )

        # Stage 2: Solve
        candidate_rubrics = self.solve(query, branches)
        if not candidate_rubrics:
            _logger.error(f"Stage 2 Solve failed, query='{query[:30]}'")
            return None
        _logger.info(
            f"Stage 2 Solve done, {len(candidate_rubrics.get('candidate_rubrics', []))} candidates, "
            f"query='{query[:30]}'"
        )

        # Stage 3: Merge
        final_rubric = self.merge(query, candidate_rubrics)
        if not final_rubric:
            _logger.error(f"Stage 3 Merge failed, query='{query[:30]}'")
            return None
        _logger.info(
            f"Stage 3 Merge done, {len(final_rubric.get('rubric_dimensions', []))} dimensions, "
            f"query='{query[:30]}'"
        )

        return {
            "branches": branches,
            "candidate_rubrics": candidate_rubrics,
            "final_rubric": final_rubric,
        }

    @staticmethod
    def _safe_extract_json(text: str) -> dict | None:
        """Safely extract a JSON object from model output."""
        text = text.strip()
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
        text = text.strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError:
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
    generator: RubricGenerator,
) -> dict:
    """
    Process a single record through the BSM-Q three-stage pipeline.

    Args:
        item: (query_id, info_dict)
        generator: RubricGenerator instance

    Returns:
        Processing result dict
    """
    query_id, info = item
    keyword    = info.get("keyword", "")
    first_cate = info.get("first_cate", "")

    result = generator.generate(query=keyword)

    return {
        "query_id":    query_id,
        "keyword":     keyword,
        "first_cate":  first_cate,
        "second_cate": info.get("second_cate", ""),
        "third_cate":  info.get("third_cate", ""),
        "success":     result is not None,
        "pipeline_result": result,  # contains branches / candidate_rubrics / final_rubric
    }


# ==================== Output Format ====================

def _flatten_record(record: dict) -> dict:
    """
    Flatten to the final save format:
    {
        "query_id": ...,
        "query": ...,
        "first_cate": ...,
        "intent_analysis": ...,
        "branches": [...],
        "candidate_rubrics": [...],
        "rubric_dimensions": [...]
    }
    """
    pipeline        = record.get("pipeline_result") or {}
    branches_data   = pipeline.get("branches") or {}
    candidates_data = pipeline.get("candidate_rubrics") or {}
    final_rubric    = pipeline.get("final_rubric") or {}

    return {
        "query_id":    record.get("query_id", ""),
        "query":       record.get("keyword", ""),
        "first_cate":  record.get("first_cate", ""),
        "intent_analysis": final_rubric.get("intent_analysis", ""),
        "branches":    branches_data.get("branches", []),
        "candidate_rubrics": candidates_data.get("candidate_rubrics", []),
        "rubric_dimensions": [
            {
                "dimension_name":         d.get("dimension_name", ""),
                "good_response_criteria": d.get("good_response_criteria", ""),
                "bad_response_criteria":  d.get("bad_response_criteria", ""),
                "source_branch_ids":      d.get("source_branch_ids", []),
            }
            for d in final_rubric.get("rubric_dimensions", [])
        ],
    }


def _save_results(
    output_file: str,
    results: list[dict],
    original_items: list[tuple],
) -> None:
    """
    Sort results in the original input order, flatten to a concise format,
    and save to file. Only successful records are saved.
    """
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    order_map = {qid: idx for idx, (qid, _) in enumerate(original_items)}
    sorted_results = sorted(
        results,
        key=lambda r: order_map.get(r.get("query_id", ""), float("inf")),
    )
    flattened = [
        _flatten_record(r)
        for r in sorted_results
        if r.get("success")
    ]
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(flattened, f, ensure_ascii=False, indent=2)


# ==================== Main Flow ====================

def run(
    input_file: str  = INPUT_FILE,
    output_file: str = OUTPUT_FILE,
    base_url: str    = "",
    model: str       = "",
    temperature: float = 0.6,
    max_tokens: int  = 8192,
    workers: int     = 8,
    retries: int     = 20,
    max_samples: int = 0,
):
    # ---------- Load input data (score_diff JSON) ----------
    _logger.info(f"Loading input data: {input_file}")
    with open(input_file, "r", encoding="utf-8") as f:
        diff_data: list[dict] = json.load(f)

    items: list[tuple[str, dict]] = []
    for idx, item in enumerate(diff_data):
        query = item.get("query", "")
        if not query:
            continue
        items.append((str(idx), {
            "keyword":    query,
            "first_cate": "",
            "second_cate": "",
            "third_cate":  "",
        }))

    if max_samples > 0:
        items = items[:max_samples]
    _logger.info(f"Total records to process: {len(items)}")

    # ---------- Resume: load existing output ----------
    existing_results: dict[str, dict] = {}
    if os.path.exists(output_file):
        try:
            with open(output_file, "r", encoding="utf-8") as f:
                existing_list = json.load(f)
            for rec in existing_list:
                qid = rec.get("query_id")
                if qid:
                    existing_results[qid] = {
                        "query_id":  qid,
                        "keyword":   rec.get("query", ""),
                        "first_cate": rec.get("first_cate", ""),
                        "success":   True,
                        "pipeline_result": {
                            "branches":         {"branches": rec.get("branches", [])},
                            "candidate_rubrics": {"candidate_rubrics": rec.get("candidate_rubrics", [])},
                            "final_rubric": {
                                "intent_analysis": rec.get("intent_analysis", ""),
                                "rubric_dimensions": rec.get("rubric_dimensions", []),
                            },
                        },
                    }
            _logger.info(f"Resume: found {len(existing_results)} already-successful records, skipping them.")
        except Exception as e:
            _logger.warning(f"Failed to load existing results, starting from scratch: {e}")

    # ---------- Filter already-processed records ----------
    items_to_process = [
        (qid, info) for qid, info in items if qid not in existing_results
    ]
    _logger.info(f"Records actually to process: {len(items_to_process)}")

    generator = RubricGenerator(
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
            executor.submit(process_single, item, generator): item
            for item in items_to_process
        }

        for i, future in enumerate(as_completed(future_to_item), 1):
            try:
                res = future.result()
                new_results.append(res)
            except Exception as e:
                item = future_to_item[future]
                _logger.error(f"query_id={item[0]} raised exception: {e}")
                new_results.append({
                    "query_id":    item[0],
                    "keyword":     item[1].get("keyword", ""),
                    "first_cate":  item[1].get("first_cate", ""),
                    "success":     False,
                    "pipeline_result": None,
                    "error":       str(e),
                })

            if i % 50 == 0 or i == len(items_to_process):
                elapsed = time.time() - t_start
                success_count = sum(1 for r in new_results if r.get("success"))
                _logger.info(
                    f"Progress: {i}/{len(items_to_process)} | Success: {success_count} | Elapsed: {elapsed:.1f}s"
                )
                # Intermediate save every 50 records
                _save_results(
                    output_file,
                    list(existing_results.values()) + new_results,
                    items,
                )

    # ---------- Final save ----------
    all_results = list(existing_results.values()) + new_results
    _save_results(output_file, all_results, items)

    total_elapsed = time.time() - t_start
    success_count = sum(1 for r in all_results if r.get("success"))
    _logger.info(
        f"Done! Total: {len(all_results)} | Success: {success_count} | "
        f"Failed: {len(all_results) - success_count} | Elapsed: {total_elapsed:.1f}s"
    )
    _logger.info(f"Results saved to: {output_file}")


# ==================== Entry Point ====================

def main():
    parser = argparse.ArgumentParser(
        description="BSM-Q Rubric Generator (Three-Stage Pipeline · diff input)"
    )
    parser.add_argument(
        "--input",
        type=str,
        default=INPUT_FILE,
        help="Input JSON file (score_diff_*.json format, array of objects with 'query' field)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=OUTPUT_FILE,
        help="Output JSON file path",
    )
    parser.add_argument(
        "--api_key",
        type=str,
        default=None,
        help="(Optional) Specify a single API key; if omitted, a random key is selected from API_KEYS.",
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
        default="",
        help="Model name",
    )
    parser.add_argument("--temperature", type=float, default=0.6,  help="Temperature")
    parser.add_argument("--max_tokens",  type=int,   default=4096, help="Max output tokens")
    parser.add_argument("--workers",     type=int,   default=8,    help="Concurrent threads")
    parser.add_argument("--retries",     type=int,   default=20,   help="Max retry attempts on failure")
    parser.add_argument(
        "--max_samples",
        type=int,
        default=0,
        help="Max records to process (0 = all)",
    )

    args = parser.parse_args()

    if args.api_key:
        global API_KEYS
        API_KEYS = [args.api_key]

    run(
        input_file=args.input,
        output_file=args.output,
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
