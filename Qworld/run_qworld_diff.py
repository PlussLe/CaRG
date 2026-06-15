"""

Usage:
    python run_qworld_diff.py -o output/qworld_criteria_diff_gemini.json
    python run_qworld_diff.py -o output/qworld_criteria_diff_gemini.json --model gemini-3.1-pro-preview --workers 8
    python run_qworld_diff.py -o output/qworld_criteria_diff_gemini.json --resume
    python run_qworld_diff.py -o output/qworld_criteria_diff_gemini.json --max-samples 10 --debug
"""

import argparse
import json
import logging
import os
import sys
from typing import Dict, List, Optional

# ==================== Logging ====================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
_logger = logging.getLogger(__name__)

# ==================== Constants ====================

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
QWORLD_DIR = os.path.join(BASE_DIR, "github.com", "mims-harvard", "Qworld.git")

INPUT_FILE  = ""
OUTPUT_DIR  = os.path.join(BASE_DIR, "output")
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "qworld_criteria_diff_gemini.json")

# Default API Key pool (consistent with run_qworld.py / compare_rubric.py)
_DEFAULT_API_KEYS = [
]

_BASE_URL = ""


# ==================== Data Loading ====================

def load_input(filepath: str) -> List[Dict]:
    """
    Load a score_diff JSON file and build it into the list[dict] format required by Qworld.

    Input format (score_diff_*.json):
      [{"query": "...", "answer_A score": ..., "answer_B score": ..., "higher scorer": "..."}, ...]

    Output format (Qworld list):
      [{"id": "0", "question": "..."}, {"id": "1", "question": "..."}, ...]

    query_id is replaced by the list index str(idx).
    """
    _logger.info(f"Loading input file: {filepath}")
    with open(filepath, "r", encoding="utf-8") as f:
        diff_data: list[dict] = json.load(f)

    items = []
    for idx, item in enumerate(diff_data):
        query = item.get("query", "")
        if not query:
            continue
        items.append({
            "id":       str(idx),
            "question": query,
        })

    _logger.info(f"Built {len(items)} records from score_diff format (query -> question, idx -> id)")
    return items


# ==================== Main Pipeline ====================

def run(
    input_file: str  = INPUT_FILE,
    output_file: str = OUTPUT_FILE,
    model: str       = "",
    base_url: str    = _BASE_URL,
    api_keys: Optional[List[str]] = None,
    temperature: float = 0.4,
    n_scenario_expands: int = 3,
    n_perspective_expands: int = 4,
    n_criteria_expands: int = 3,
    dedup_threshold: float = 0.6,
    max_workers: int = 8,
    max_retries: int = 10,
    max_samples: int = 0,
    resume: bool = False,
    debug: bool = False,
    init_scenarios: int = 2,
    init_perspectives: int = 2,
):
    # ---- Add Qworld package directory to sys.path ----
    if QWORLD_DIR not in sys.path:
        sys.path.insert(0, QWORLD_DIR)

    from qworld import CriteriaGenerator  # noqa: E402

    # ---- API Key pool resolution ----
    # Priority: command-line --api-keys > env var AIGC_API_KEYS > default built-in pool
    env_keys = [
        k.strip()
        for k in os.environ.get("AIGC_API_KEYS", "").split(",")
        if k.strip()
    ]
    if api_keys:
        resolved_keys = list(api_keys)
        _logger.info(f"Using API Key pool from command line ({len(resolved_keys)} keys)")
    elif env_keys:
        resolved_keys = env_keys
        _logger.info(f"Using API Key pool from env var AIGC_API_KEYS ({len(resolved_keys)} keys)")
    else:
        resolved_keys = list(_DEFAULT_API_KEYS)
        _logger.info(f"Using default built-in API Key pool ({len(resolved_keys)} keys)")

    # ---- Load input data ----
    items = load_input(input_file)

    if max_samples > 0:
        items = items[:max_samples]
        _logger.info(f"--max-samples={max_samples}, truncating to first {len(items)} records")

    # ---- Resume from checkpoint: filter already-processed records ----
    existing: List[Dict] = []
    if resume and os.path.exists(output_file):
        try:
            with open(output_file, "r", encoding="utf-8") as f:
                existing = json.load(f)
            done_ids = {
                r.get("id") or r.get("prompt_id")
                for r in existing
                if "final_criteria" in r
            }
            items = [item for item in items if item.get("id") not in done_ids]
            _logger.info(f"Resume: {len(done_ids)} records already completed, {len(items)} remaining")
        except Exception as e:
            _logger.warning(f"Failed to read existing output, starting from scratch: {e}")
            existing = []

    if not items:
        _logger.info("No records to process, exiting.")
        return

    _logger.info(f"To process: {len(items)} | model: {model} | workers: {max_workers}")
    _logger.info(f"base_url: {base_url}")
    _logger.info(
        f"Pipeline params: init_scenarios={init_scenarios}, init_perspectives={init_perspectives}, "
        f"scenario_expands={n_scenario_expands}, "
        f"perspective_expands={n_perspective_expands}, "
        f"criteria_expands={n_criteria_expands}, "
        f"dedup_threshold={dedup_threshold}"
    )

    # ---- Initialize CriteriaGenerator (provider) ----
    gen = CriteriaGenerator(
        model=model,
        base_url=base_url,
        api_keys=resolved_keys,   
        temperature=temperature,
        n_scenario_expands=n_scenario_expands,
        n_perspective_expands=n_perspective_expands,
        n_criteria_expands=n_criteria_expands,
        dedup_threshold=dedup_threshold,
        max_workers=max_workers,
        max_retries=max_retries,
        debug=debug,
        init_scenarios=init_scenarios,
        init_perspectives=init_perspectives,
    )

    _logger.info(f"provider: {gen.provider}")  

    # ---- Generate ----
    results = gen.generate(items)

    # ---- Merge and save ----
    all_results = existing + (results if isinstance(results, list) else [results])
    os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)

    success = sum(1 for r in results if "error" not in r) if isinstance(results, list) else (1 if "error" not in results else 0)
    total = len(results) if isinstance(results, list) else 1
    _logger.info(f"Done! Success: {success}/{total}. Results saved to: {output_file}")


# ==================== Entry Point ====================

def main():
    parser = argparse.ArgumentParser(
        description="Run Qworld Criteria Generator (diff input version)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "-i", "--input", default=INPUT_FILE,
        help=f"Input JSON file path (score_diff_*.json format, default: {INPUT_FILE})",
    )
    parser.add_argument(
        "-o", "--output", default=OUTPUT_FILE,
        help=f"Output JSON file path (default: {OUTPUT_FILE})",
    )
    parser.add_argument(
        "-m", "--model", default="",
        help="Model name (default: )",
    )
    parser.add_argument(
        "--base-url", default=_BASE_URL,
        help=f"API base URL (default: {_BASE_URL})",
    )
    parser.add_argument(
        "--api-keys", default=None,
        help="Comma-separated list of API Keys (overrides default pool and AIGC_API_KEYS env var)",
    )
    parser.add_argument(
        "--temperature", type=float, default=0.4,
        help="Generation temperature (default: 0.4)",
    )
    parser.add_argument(
        "--n-scenario-expands", type=int, default=3,
        help="Number of scenario expansion rounds (default: 3)",
    )
    parser.add_argument(
        "--n-perspective-expands", type=int, default=4,
        help="Number of perspective expansion rounds (default: 4)",
    )
    parser.add_argument(
        "--init-scenarios", type=int, default=2,
        help="Initial number of scenarios to generate (default: 2)",
    )
    parser.add_argument(
        "--init-perspectives", type=int, default=2,
        help="Initial number of perspectives per scenario to generate (default: 2)",
    )
    parser.add_argument(
        "--n-criteria-expands", type=int, default=3,
        help="Number of criteria expansion rounds (default: 3)",
    )
    parser.add_argument(
        "--dedup-threshold", type=float, default=0.6,
        help="Deduplication cosine similarity threshold (default: 0.6)",
    )
    parser.add_argument(
        "--workers", type=int, default=8,
        help="Number of concurrent threads (default: 8)",
    )
    parser.add_argument(
        "--max-retries", type=int, default=10,
        help="Max LLM call retry count (default: 10)",
    )
    parser.add_argument(
        "--max-samples", type=int, default=0,
        help="Max records to process, 0 = all (default: 0)",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Enable resume from checkpoint, skipping records with existing final_criteria",
    )
    parser.add_argument(
        "--debug", action="store_true",
        help="Print raw LLM responses (for debugging)",
    )

    args = parser.parse_args()

    # Parse api_keys argument
    api_keys = None
    if args.api_keys:
        api_keys = [k.strip() for k in args.api_keys.split(",") if k.strip()]
        _logger.info(f"Command-line api_keys: {len(api_keys)} keys")

    run(
        input_file=args.input,
        output_file=args.output,
        model=args.model,
        base_url=args.base_url,
        api_keys=api_keys,
        temperature=args.temperature,
        n_scenario_expands=args.n_scenario_expands,
        n_perspective_expands=args.n_perspective_expands,
        n_criteria_expands=args.n_criteria_expands,
        dedup_threshold=args.dedup_threshold,
        max_workers=args.workers,
        max_retries=args.max_retries,
        max_samples=args.max_samples,
        resume=args.resume,
        debug=args.debug,
        init_scenarios=args.init_scenarios,
        init_perspectives=args.init_perspectives,
    )


if __name__ == "__main__":
    main()
