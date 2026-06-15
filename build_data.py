"""
build_data.py
Call LLM based on queries to generate structured "Evaluation Dimensions".

Usage:
    python build_data.py \
        --input  data/sampled_query_ids.json \
        --output data/dimensions_output.json \
        --api_key <YOUR_API_KEY> \
        --model  Qwen3-235B-A22B \
        --prompt_version v1 \
        --workers 8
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

from prompt import get_prompt, SUPPORTED_VERSIONS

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

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
_logger = logging.getLogger(__name__)


# ==================== LLM Call Wrapper ====================

class DimensionGenerator:
    """Call LLM to generate evaluation dimensions"""

    def __init__(
        self,
        base_url: str = "",
        model: str = "",
        temperature: float = 0.6,
        max_tokens: int = 4096,
        retries: int = 3,
        prompt_version: str = "v1",
    ):
        self.base_url = base_url
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.retries = retries
        self.prompt_cfg = get_prompt(prompt_version)

    def generate(self, query: str, first_cate: str = "") -> dict | None:
        """
        Generate evaluation dimensions for a single query.
        Returns parsed dict, or None on failure.
        """
        user_content = self.prompt_cfg.user_template.format(
            first_cate=first_cate or "unknown", query=query
        )

        for attempt in range(1, self.retries + 1):
            try:
                # Randomly pick an API key for each request to distribute concurrency pressure
                api_key = pick_api_key()
                client = OpenAI(api_key=api_key, base_url=self.base_url)
                response = client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": self.prompt_cfg.system},
                        {"role": "user", "content": user_content},
                    ],
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )
                raw = response.choices[0].message.content
                result = self._safe_extract_json(raw)
                if result:
                    return result
                _logger.warning(f"[Attempt {attempt}] JSON parse failed, raw content: {raw[:200]}")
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
            # Try to extract {...} part
            match = re.search(r"\{.*\}", text, re.DOTALL)
            if match:
                try:
                    return json.loads(match.group(0))
                except json.JSONDecodeError:
                    pass
        return None


# ==================== Concurrent Processing ====================

def process_single(item: tuple[str, dict], generator: DimensionGenerator) -> dict:
    """
    Process a single record.
    item: (query_id, info_dict)  info_dict contains keyword / first_cate / second_cate / third_cate
    """
    query_id, info = item
    keyword = info.get("keyword", "")
    first_cate = info.get("first_cate", "")

    result = generator.generate(keyword, first_cate=first_cate)

    return {
        "query_id": query_id,
        "keyword": keyword,
        "first_cate": info.get("first_cate", ""),
        "second_cate": info.get("second_cate", ""),
        "third_cate": info.get("third_cate", ""),
        "success": result is not None,
        "dimensions": result,
    }


def _build_output_path(output_file: str, prompt_version: str) -> str:
    """
    Insert version number before the file extension in the output path.
    Example: data/dimensions_output.json + v1 -> data/dimensions_output_v1.json
    """
    base, ext = os.path.splitext(output_file)
    return f"{base}_{prompt_version}{ext}"


def run(
    input_file: str,
    output_file: str,
    base_url: str = "",
    model: str = "",
    temperature: float = 0.6,
    max_tokens: int = 4096,
    workers: int = 8,
    retries: int = 3,
    max_samples: int = 0,
    prompt_version: str = "v1",
):
    # Build actual output path based on version
    versioned_output = _build_output_path(output_file, prompt_version)
    _logger.info(f"Prompt version: {prompt_version}")
    _logger.info(f"Output path: {versioned_output}")

    # Load data
    _logger.info(f"Loading data: {input_file}")
    with open(input_file, "r", encoding="utf-8") as f:
        data: dict = json.load(f)

    items = list(data.items())
    if max_samples > 0:
        items = items[:max_samples]
    _logger.info(f"Total {len(items)} records to process")

    generator = DimensionGenerator(
        base_url=base_url,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        retries=retries,
        prompt_version=prompt_version,
    )

    results = []
    t_start = time.time()

    with ThreadPoolExecutor(max_workers=workers) as executor:
        future_to_item = {
            executor.submit(process_single, item, generator): item
            for item in items
        }

        for i, future in enumerate(as_completed(future_to_item), 1):
            try:
                res = future.result()
                results.append(res)
            except Exception as e:
                item = future_to_item[future]
                _logger.error(f"❌ query_id={item[0]} processing error: {e}")
                results.append({
                    "query_id": item[0],
                    "keyword": item[1].get("keyword", ""),
                    "success": False,
                    "dimensions": None,
                    "error": str(e),
                })

            if i % 50 == 0 or i == len(items):
                elapsed = time.time() - t_start
                success_count = sum(1 for r in results if r.get("success"))
                _logger.info(
                    f"Progress: {i}/{len(items)} | Success: {success_count} | Elapsed: {elapsed:.1f}s"
                )

    # Save raw per-record results
    with open(versioned_output, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    total_elapsed = time.time() - t_start
    success_count = sum(1 for r in results if r.get("success"))
    _logger.info(
        f"✅ Done! Total: {len(results)} | Success: {success_count} | Failed: {len(results) - success_count} | Elapsed: {total_elapsed:.1f}s"
    )
    _logger.info(f"Raw results saved to: {versioned_output}")

    # ---- Aggregate processing ----
    aggregated = _aggregate_results(results)
    agg_file = versioned_output.replace(".json", "_aggregated.json")
    with open(agg_file, "w", encoding="utf-8") as f:
        json.dump(aggregated, f, ensure_ascii=False, indent=2)
    _logger.info(f"Aggregated results saved to: {agg_file}")


def _aggregate_results(results: list) -> dict:
    """
    Aggregate all model results:
    - common_dimensions: deduplicated common dimensions across all records (by dimension_name)
    - specific_dimensions: grouped by first-level category, deduplicated per category

    Return structure:
    {
      "common_dimensions": [ {dimension_name, user_expectation, good_case, bad_case}, ... ],
      "specific_dimensions": {
        "Food": [ {dimension_name, user_expectation, good_case, bad_case}, ... ],
        "Beauty": [ ... ],
        ...
      }
    }
    """
    # Use dict for deduplication (key = dimension_name, keep first occurrence)
    common_seen: dict[str, dict] = {}
    specific_seen: dict[str, dict[str, dict]] = {}  # first_cate -> {dim_name -> dim_dict}

    for record in results:
        if not record.get("success") or not record.get("dimensions"):
            continue

        dims = record["dimensions"]
        first_cate = record.get("first_cate", "unknown")

        # Aggregate common_dimensions
        for dim in dims.get("common_dimensions", []):
            name = dim.get("dimension_name", "").strip()
            if name and name not in common_seen:
                common_seen[name] = dim

        # Aggregate specific_dimensions (grouped by first-level category)
        if first_cate not in specific_seen:
            specific_seen[first_cate] = {}
        for dim in dims.get("specific_dimensions", []):
            name = dim.get("dimension_name", "").strip()
            if name and name not in specific_seen[first_cate]:
                specific_seen[first_cate][name] = dim

    # Convert to list format
    aggregated = {
        "common_dimensions": list(common_seen.values()),
        "specific_dimensions": {
            cate: list(dims.values())
            for cate, dims in specific_seen.items()
        },
    }
    return aggregated


# ==================== Main Entry ====================

def main():
    parser = argparse.ArgumentParser(description="Query Evaluation Dimension Generator")
    parser.add_argument(
        "--input",
        type=str,
        default="",
        help="Input JSON file (sampled_query_ids.json format)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="",
        help="Output JSON file path (version number will be appended automatically)",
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
        default="",
        help="Model name",
    )
    parser.add_argument("--temperature", type=float, default=0.6, help="Temperature parameter")
    parser.add_argument("--max_tokens", type=int, default=4096, help="Maximum token count")
    parser.add_argument("--workers", type=int, default=8, help="Number of concurrent threads")
    parser.add_argument("--retries", type=int, default=3, help="Retry count on failure")
    parser.add_argument(
        "--max_samples",
        type=int,
        default=0,
        help="Maximum number of records to process (0 means all)",
    )
    parser.add_argument(
        "--prompt_version",
        type=str,
        default="v1",
        choices=SUPPORTED_VERSIONS,
        help=f"Prompt version, options: {SUPPORTED_VERSIONS}",
    )

    args = parser.parse_args()

    # If a single key is passed via command line, override the API_KEYS list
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
        prompt_version=args.prompt_version,
    )


if __name__ == "__main__":
    main()
