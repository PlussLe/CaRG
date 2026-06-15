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
OUTPUT_FILE = os.path.join("", "score_rubric_qworld_diff_gemini_v2.json")

# ==================== Global Parameters ====================
LLM_BASE_URL = ""
LLM_MODEL_NAME = ""
LLM_TEMPERATURE = 0.0
LLM_MAX_TOKENS = 16384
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

SYSTEM_PROMPT = """You are an absolutely neutral, extremely strict search quality evaluation expert. \
Your core task is: strictly following the [Dedicated Scoring Rubric] I provide, \
conduct a double-blind comparative scoring of two model-generated answers (Answer A and Answer B), \
and select the best-performing answer. \
[Model response description] Structure note:
<Model Response Description>"""

# USER_TEMPLATE uses % placeholders for concatenation to avoid curly braces in rubric_json
# being misinterpreted by str.format()
_USER_TEMPLATE_PARTS = (
    """# Evaluation Task

I will provide you with a [User Query], the [Intent Analysis] of that query, \
and a [Dedicated Scoring Rubric] customized for that query.

Please carefully read [Answer A] and [Answer B], and strictly evaluate and score them \
one by one according to each dimension in the rubric.

# Strict Guidelines

1. **Strictly follow the rubric**: You must not score based on subjective feelings. \
Your scores must **strictly correspond** to each `criterion` in the rubric and its associated `points` (full marks).

2. **Find textual evidence**: When providing reasoning for each dimension's score, \
you must cite specific original text from Answer A or Answer B as evidence.

3. **Penalize hallucinations and factual errors**: If an answer violates the evaluation \
standards in the rubric, that item's score should be significantly reduced.

4. **Scoring scale (proportional)**: Each criterion has a corresponding `points` full-mark value. \
Score in the range of 0 to full marks:
   - Full marks: fully satisfies the criterion, perfect performance.
   - 0 points: completely fails to satisfy, contains fatal errors or omissions.
   - Intermediate score: scored linearly based on degree of satisfaction.

# Input Data

**User Query**: [""",
    # slot: query
    """]

**Intent Analysis**: [""",
    # slot: intent_analysis
    """]

**[Dedicated Scoring Rubric]** (each item includes criterion description `criterion`, \
full marks `points`, and rationale `reasoning`):
""",
    # slot: rubric_json
    """\n
====================
**[Answer A]**:
""",
    # slot: response_A
    """\n
====================
**[Answer B]**:
""",
    # slot: response_B
    """\n
# Output Format

Please output valid JSON strictly, **do not** include any Markdown code block markers (e.g. ```json) \
or extra explanatory text. Start directly with `{` and end with `}`:
{
  "dimension_evaluations": [
    {
      "criterion": "Original text of the evaluation criterion from the rubric",
      "max_points": 0,
      "reasoning_A": "[Based on this criterion] Performance of Answer A, cite specific original text as evidence.",
      "score_A": 0,
      "reasoning_B": "[Based on this criterion] Performance of Answer B, cite specific original text as evidence.",
      "score_B": 0
    }
  ],
  "summary": {
    "total_score_A": 0,
    "total_score_B": 0,
    "overall_reasoning": "Comprehensive summary of the strengths and weaknesses of both answers, explaining why the winner is better.",
    "winner": "A"
  }
}""",
)


def _build_user_prompt(
    query: str,
    intent_analysis: str,
    rubric_json: str,
    response_A: str,
    response_B: str,
) -> str:
    """Concatenate User Prompt, avoiding curly braces in rubric_json being misinterpreted by str.format()."""
    parts = _USER_TEMPLATE_PARTS
    return (
        parts[0] + query
        + parts[1] + intent_analysis
        + parts[2] + rubric_json
        + parts[3] + response_A
        + parts[4] + response_B
        + parts[5]
    )

# ==================== LLM Scoring Wrapper ====================

class RubricScorer:
    def __init__(
        self,
        base_url: str = LLM_BASE_URL,
        model: str = LLM_MODEL_NAME,
        temperature: float = LLM_TEMPERATURE,  # Lower temperature recommended for scoring tasks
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
        user_content = _build_user_prompt(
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
                _logger.warning(f"[Attempt {attempt}] JSON parse failed, query='{query[:30]}'")
            except Exception as e:
                _logger.warning(f"[Attempt {attempt}/{self.retries}] Call failed: {e}")
                if attempt < self.retries:
                    time.sleep(3)

        _logger.error(f"query='{query[:30]}' scoring completely failed, giving up")
        return None

    @staticmethod
    def _safe_extract_json(text: str) -> dict | None:
        """Extract valid JSON from model output, compatible with various markdown-wrapped and truncated formats."""
        if not text:
            return None
        text = text.strip()

        # 1. Strip markdown code blocks (handles multi-line and nested cases)
        text = re.sub(r"^```(?:json)?[\s]*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"[\s]*```$", "", text, flags=re.IGNORECASE)
        text = text.strip()

        # 2. Direct parsing
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        # 3. Extract outermost { ... } (greedy match, from first { to last })
        candidate = None
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            candidate = text[start:end + 1]
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                pass

        # 4. Attempt to fix common truncations: add missing ] and }
        if candidate is None:
            candidate = text[text.find("{"):] if "{" in text else text
        for suffix in ["}", "]", "}]", "}]}", "}]}}", "\"}}",  "]}}"]:
            try:
                return json.loads(candidate + suffix)
            except Exception:
                pass

        # 5. Regex fallback: greedy match any {...} block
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

    # Qworld format: final_criteria list, no intent_analysis
    intent = ""
    dims = rubric_info.get("final_criteria", [])

    # Double-blind: randomly shuffle A and B to eliminate positional bias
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

        # Re-map dimension scores and reasoning (Qworld uses criterion instead of dimension_name)
        for d in eval_result.get("dimension_evaluations", []):
            mapped_result["dimension_evaluations"].append({
                "criterion": d.get("criterion", d.get("dimension_name", "")),
                "max_points": d.get("max_points", 0),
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
    # 1. Load Rubric data
    _logger.info(f"Loading Rubric: {rubric_file}")
    with open(rubric_file, "r", encoding="utf-8") as f:
        rubric_data = json.load(f)

    # Qworld diff format: use question field as key (corresponds to query field in model responses)
    rubric_dict = {item.get("question"): item for item in rubric_data if item.get("question")}

    # 2. Load model responses
    _logger.info(f"Loading Model answer_A responses: {model_a_file}")
    with open(model_a_file, "r", encoding="utf-8") as f:
        res_answer_A = [json.loads(line) for line in f if line.strip()]
    dict_answer_A = {item.get("query"): item.get("final_answer", "") for item in res_answer_A if item.get("query")}

    _logger.info(f"Loading Model answer_B responses: {model_b_file}")
    with open(model_b_file, "r", encoding="utf-8") as f:
        res_answer_B = [json.loads(line) for line in f if line.strip()]
    dict_answer_B = {item.get("query"): item.get("final_answer", "") for item in res_answer_B if item.get("query")}

    # 3. Build merged data
    merged_items = []
    for q, rubric_info in rubric_dict.items():
        ans_a = dict_answer_A.get(q)
        ans_b = dict_answer_B.get(q)
        if ans_a is not None and ans_b is not None:
            merged_items.append({
                "query": q,
                "rubric": rubric_info,
                "ans_answer_A": ans_a,
                "ans_answer_B": ans_b
            })

    if max_samples > 0:
        merged_items = merged_items[:max_samples]
    _logger.info(f"Matched {len(merged_items)} valid queries with responses from both models and a Rubric")

    # 4. Resume from checkpoint
    existing_results = {}
    if os.path.exists(output_file):
        try:
            with open(output_file, "r", encoding="utf-8") as f:
                existing_list = json.load(f)
            for rec in existing_list:
                if rec.get("success") and rec.get("query"):
                    existing_results[rec["query"]] = rec
            _logger.info(f"Resume: found {len(existing_results)} successfully evaluated records")
        except Exception as e:
            _logger.warning(f"Failed to read checkpoint results: {e}")

    items_to_process = [item for item in merged_items if item["query"] not in existing_results]
    _logger.info(f"Actually need to process: {len(items_to_process)} records")

    # 5. Concurrent evaluation
    _logger.info(
        f"LLM params: base_url={base_url}, model={model_name}, "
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
                _logger.error(f"query='{item['query'][:30]}' raised an exception: {e}")
                new_results.append({
                    "query": item["query"],
                    "success": False,
                    "error": str(e)
                })

            if i % 10 == 0 or i == len(items_to_process):
                elapsed = time.time() - t_start
                suc_cnt = sum(1 for r in new_results if r.get("success"))
                _logger.info(f"Progress: {i}/{len(items_to_process)} | Success: {suc_cnt} | Elapsed: {elapsed:.1f}s")

                # Save incrementally
                all_res = list(existing_results.values()) + new_results
                with open(output_file, "w", encoding="utf-8") as f:
                    json.dump(all_res, f, ensure_ascii=False, indent=2)

    # 6. Final save
    all_results = list(existing_results.values()) + new_results
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)

    _logger.info("Evaluation task completed!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Rubric Model Double-Blind Evaluation Scoring")
    parser.add_argument("--rubric_file", type=str, default=RUBRIC_FILE, help="Rubric scoring JSON file")
    parser.add_argument("--model_answer_A_file", type=str, default=MODEL_A_FILE, help="Model answer_A response JSONL file")
    parser.add_argument("--model_answer_B_file", type=str, default=MODEL_B_FILE, help="Model answer_B response JSONL file")
    parser.add_argument("--output", type=str, default=OUTPUT_FILE, help="Output results save path")
    parser.add_argument("--base_url", type=str, default=LLM_BASE_URL, help="LLM service URL")
    parser.add_argument("--model", type=str, default=LLM_MODEL_NAME, help="LLM model name for scoring")
    parser.add_argument("--temperature", type=float, default=LLM_TEMPERATURE, help="LLM temperature parameter")
    parser.add_argument("--max_tokens", type=int, default=LLM_MAX_TOKENS, help="LLM max output token count")
    parser.add_argument("--retries", type=int, default=LLM_RETRIES, help="LLM failure retry count")
    parser.add_argument("--workers", type=int, default=8, help="Concurrency count")
    parser.add_argument("--max_samples", type=int, default=0, help="Max evaluation records")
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
        max_samples=args.max_samples
    )
