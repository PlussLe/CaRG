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
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

RUBRIC_FILE = ""
MODEL_A_FILE = ""
MODEL_B_FILE = ""
OUTPUT_FILE = os.path.join("", "score_rubric_tickq_diff_gemini_v2.json")

# ==================== Global Parameters ====================
LLM_BASE_URL = ""
LLM_MODEL_NAME = ""
LLM_TEMPERATURE = 0.0
LLM_MAX_TOKENS = 4096
LLM_RETRIES = 10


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

# ==================== Prompts ====================

SYSTEM_PROMPT = """You are an absolutely neutral and extremely strict search quality evaluation expert. Your core task is: strictly follow the [Dedicated Scoring Rubric] I provide, perform a double-blind comparative scoring of two LLM-generated responses (Response A and Response B), and select the best one. [LLM Response Description]:
<model_response_description>"""

USER_TEMPLATE = """\
# Evaluation Task

I will provide you with a [User Query], an [Intent Analysis] of the query, and a [Dedicated Scoring Rubric] specifically designed for this query.

Please carefully read [Response A] and [Response B], and evaluate and score them one by one according to each dimension in the rubric.

# Strict Guidelines

1. **Absolute Fidelity to the Rubric**: You must not score based on subjective feelings. Your scores must **strictly correspond** to `good_response_criteria` (bonus criteria) and `bad_response_criteria` (penalty criteria) in each rubric dimension.

2. **Find Textual Evidence**: When providing the scoring rationale for each dimension, you must cite specific verbatim text from Response A or Response B as evidence.

3. **Strictly Penalize Hallucinations and Factual Errors**: If a response violates the `bad_response_criteria` in the rubric, that dimension must receive an extremely low score.

4. **Scoring Scale (1-5)**:
   - [5] Perfect: Fully meets the high-score criteria, rich and accurate in detail.
   - [4] Excellent: Basically meets the high-score criteria, no factual errors.
   - [3] Passing: Mediocre response, no obvious strengths or violations of penalty criteria.
   - [2] Poor: Has flaws, partially violates the penalty criteria.
   - [1] Very Poor: Severely violates the penalty criteria, contains fatal hallucinations or misleading information.

# Inputs

**User Query**: [{query}]

**Intent Analysis**: [{intent_analysis}]

**[Dedicated Scoring Rubric]**:
{rubric_json}

====================
**[Response A]**:
{response_A}

====================
**[Response B]**:
{response_B}

# Output Format

Please output strictly in JSON format, without any Markdown markers or extra explanations:
{{
  "dimension_evaluations": [
    {{
      "dimension_name": "Dimension name 1 from the rubric",
      "reasoning_A": "[Based on rubric criteria] How does Response A perform on this dimension? What evidence is cited?",
      "score_A": 0,
      "reasoning_B": "[Based on rubric criteria] How does Response B perform on this dimension? What evidence is cited?",
      "score_B": 0
    }}
  ],
  "summary": {{
    "total_score_A": 0,
    "total_score_B": 0,
    "overall_reasoning": "Comprehensive summary of the strengths and weaknesses of both responses, explaining why the winner is better.",
    "winner": "A"
  }}
}}"""

# ==================== LLM Scorer ====================

class RubricScorer:
    def __init__(
        self,
        base_url: str = LLM_BASE_URL,
        model: str = LLM_MODEL_NAME,
        temperature: float = LLM_TEMPERATURE,
        max_tokens: int = LLM_MAX_TOKENS,
        retries: int = LLM_RETRIES,
    ):
        self.base_url = base_url
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.retries = retries

    def score(
        self,
        query: str,
        intent_analysis: str,
        rubric_dimensions: list,
        ans_A: str,
        ans_B: str,
    ) -> dict | None:
        rubric_str = json.dumps(rubric_dimensions, ensure_ascii=False, indent=2)
        user_content = USER_TEMPLATE.format(
            query=query,
            intent_analysis=intent_analysis,
            rubric_json=rubric_str,
            response_A=ans_A,
            response_B=ans_B,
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
                _logger.warning(f"[Attempt {attempt}] JSON parsing failed, query='{query[:30]}'")
            except Exception as e:
                _logger.warning(f"[Attempt {attempt}/{self.retries}] API call failed: {e}")
                if attempt < self.retries:
                    time.sleep(3)

        _logger.error(f"❌ query='{query[:30]}' scoring completely failed, giving up")
        return None

    @staticmethod
    def _safe_extract_json(text: str) -> dict | None:
        text = text.strip()
        text = re.sub(r"^```(?:json)?\s*\n?", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\n?```\s*$", "", text, flags=re.IGNORECASE)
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
    item: dict,
    scorer: RubricScorer,
) -> dict:
    query = item["query"]
    ans_answer_A = item["ans_answer_A"]
    ans_answer_B = item["ans_answer_B"]
    rubric_info = item["rubric"]

    intent = rubric_info.get("intent_analysis", "")
    dims = rubric_info.get("rubric_dimensions", [])

    # Double-blind: randomly shuffle A and B to eliminate position bias
    is_answer_A_A = random.choice([True, False])
    if is_answer_A_A:
        ans_A, ans_B = ans_answer_A, ans_answer_B
    else:
        ans_A, ans_B = ans_answer_B, ans_answer_A

    eval_result = scorer.score(query, intent, dims, ans_A, ans_B)

    # Map results back to answer_A and answer_B
    mapped_result = None
    if eval_result:
        mapped_result = {
            "dimension_evaluations": [],
            "summary": {}
        }

        # Remap dimension scores and reasoning
        for d in eval_result.get("dimension_evaluations", []):
            mapped_result["dimension_evaluations"].append({
                "dimension_name": d.get("dimension_name", ""),
                "reasoning_answer_A": d.get("reasoning_A") if is_answer_A_A else d.get("reasoning_B"),
                "score_answer_A": d.get("score_A") if is_answer_A_A else d.get("score_B"),
                "reasoning_answer_B": d.get("reasoning_B") if is_answer_A_A else d.get("reasoning_A"),
                "score_answer_B": d.get("score_B") if is_answer_A_A else d.get("score_A"),
            })

        summary = eval_result.get("summary", {})
        mapped_result["summary"]["total_score_answer_A"] = summary.get("total_score_A") if is_answer_A_A else summary.get("total_score_B")
        mapped_result["summary"]["total_score_answer_B"] = summary.get("total_score_B") if is_answer_A_A else summary.get("total_score_A")
        mapped_result["summary"]["overall_reasoning"] = summary.get("overall_reasoning", "")

        raw_winner = summary.get("winner", "Tie")
        if raw_winner == "A":
            winner_model = "answer_A" if is_answer_A_A else "answer_B"
        elif raw_winner == "B":
            winner_model = "answer_B" if is_answer_A_A else "answer_A"
        else:
            winner_model = "Tie"

        mapped_result["summary"]["winner"] = winner_model

    return {
        "query": query,
        "query_id": item.get("query_id", ""),
        "is_answer_A_A": is_answer_A_A,
        "success": eval_result is not None,
        "evaluation": mapped_result,
        "raw_evaluation": eval_result
    }

# ==================== Main Pipeline ====================

def run(
    rubric_file: str = RUBRIC_FILE,
    model_a_file: str = MODEL_A_FILE,
    model_b_file: str = MODEL_B_FILE,
    output_file: str = OUTPUT_FILE,
    base_url: str = LLM_BASE_URL,
    model_name: str = LLM_MODEL_NAME,
    temperature: float = LLM_TEMPERATURE,
    max_tokens: int = LLM_MAX_TOKENS,
    retries: int = LLM_RETRIES,
    workers: int = 8,
    max_samples: int = 0
):
    # 1. Load Rubric data (TICK-Q format: use query field as key)
    _logger.info(f"Loading Rubric: {rubric_file}")
    with open(rubric_file, "r", encoding="utf-8") as f:
        rubric_data = json.load(f)

    rubric_dict = {
        item.get("query"): item
        for item in rubric_data
        if item.get("query")
    }
    _logger.info(f"Rubric total: {len(rubric_dict)} items")

    # 2. Load model responses
    _logger.info(f"Loading Model answer_A responses: {model_a_file}")
    with open(model_a_file, "r", encoding="utf-8") as f:
        res_answer_A = [json.loads(line) for line in f if line.strip()]
    dict_answer_A = {item.get("query"): item.get("final_answer", "") for item in res_answer_A if item.get("query")}

    _logger.info(f"Loading Model answer_B responses: {model_b_file}")
    with open(model_b_file, "r", encoding="utf-8") as f:
        res_answer_B = [json.loads(line) for line in f if line.strip()]
    dict_answer_B = {item.get("query"): item.get("final_answer", "") for item in res_answer_B if item.get("query")}

    # 3. Build merged dataset
    merged_items = []
    for q, rubric_info in rubric_dict.items():
        ans_a = dict_answer_A.get(q)
        ans_b = dict_answer_B.get(q)
        if ans_a is not None and ans_b is not None:
            merged_items.append({
                "query": q,
                "query_id": rubric_info.get("query_id", ""),
                "rubric": rubric_info,
                "ans_answer_A": ans_a,
                "ans_answer_B": ans_b
            })

    if max_samples > 0:
        merged_items = merged_items[:max_samples]
    _logger.info(f"Matched valid queries with responses from both models and rubric: {len(merged_items)} items")

    # 4. Resume from checkpoint
    existing_results = {}
    if os.path.exists(output_file):
        try:
            with open(output_file, "r", encoding="utf-8") as f:
                existing_list = json.load(f)
            for rec in existing_list:
                if rec.get("success") and rec.get("query"):
                    existing_results[rec["query"]] = rec
            _logger.info(f"Resume: found {len(existing_results)} already-successful records")
        except Exception as e:
            _logger.warning(f"Failed to load checkpoint results: {e}")

    items_to_process = [item for item in merged_items if item["query"] not in existing_results]
    _logger.info(f"Items to process: {len(items_to_process)}")

    # 5. Concurrent evaluation
    _logger.info(
        f"LLM parameters: base_url={base_url}, model={model_name}, "
        f"temperature={temperature}, max_tokens={max_tokens}, retries={retries}"
    )
    scorer = RubricScorer(
        base_url=base_url,
        model=model_name,
        temperature=temperature,
        max_tokens=max_tokens,
        retries=retries,
    )
    new_results = []
    t_start = time.time()

    with ThreadPoolExecutor(max_workers=workers) as executor:
        future_to_item = {
            executor.submit(process_single, item, scorer): item
            for item in items_to_process
        }

        for i, future in enumerate(as_completed(future_to_item), 1):
            item = future_to_item[future]
            try:
                res = future.result()
                new_results.append(res)
            except Exception as e:
                _logger.error(f"❌ query='{item['query'][:30]}' processing raised exception: {e}")
                new_results.append({
                    "query": item["query"],
                    "success": False,
                    "error": str(e)
                })

            if i % 10 == 0 or i == len(items_to_process):
                elapsed = time.time() - t_start
                suc_cnt = sum(1 for r in new_results if r.get("success"))
                _logger.info(f"Progress: {i}/{len(items_to_process)} | Success: {suc_cnt} | Elapsed: {elapsed:.1f}s")

                # Real-time save
                all_res = list(existing_results.values()) + new_results
                with open(output_file, "w", encoding="utf-8") as f:
                    json.dump(all_res, f, ensure_ascii=False, indent=2)

    # 6. Final save
    all_results = list(existing_results.values()) + new_results
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)

    suc_total = sum(1 for r in all_results if r.get("success"))
    _logger.info(f"✅ Evaluation complete! Total: {len(all_results)}, Success: {suc_total}, Output: {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TICK-Q Diff Rubric Double-Blind Model Evaluation")
    parser.add_argument("--rubric_file", type=str, default=RUBRIC_FILE, help="TICK-Q Diff Rubric JSON file")
    parser.add_argument("--model_answer_A_file", type=str, default=MODEL_A_FILE, help="Model answer_A responses JSONL file")
    parser.add_argument("--model_answer_B_file", type=str, default=MODEL_B_FILE, help="Model answer_B responses JSONL file")
    parser.add_argument("--output", type=str, default=OUTPUT_FILE, help="Output result file path")
    parser.add_argument("--base_url", type=str, default=LLM_BASE_URL, help="LLM service base URL")
    parser.add_argument("--model", type=str, default=LLM_MODEL_NAME, help="LLM model name for scoring")
    parser.add_argument("--temperature", type=float, default=LLM_TEMPERATURE, help="LLM temperature parameter")
    parser.add_argument("--max_tokens", type=int, default=LLM_MAX_TOKENS, help="LLM max output tokens")
    parser.add_argument("--retries", type=int, default=LLM_RETRIES, help="LLM retry count on failure")
    parser.add_argument("--workers", type=int, default=8, help="Number of concurrent workers")
    parser.add_argument("--max_samples", type=int, default=0, help="Max items to evaluate (0 means all)")
    args = parser.parse_args()

    run(
        rubric_file=args.rubric_file,
        model_a_file=args.model_answer_A_file,
        model_b_file=args.model_answer_B_file,
        output_file=args.output,
        base_url=args.base_url,
        model_name=args.model,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        retries=args.retries,
        workers=args.workers,
        max_samples=args.max_samples,
    )
