import argparse
import json
import logging
import os
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from openai import OpenAI

# ==================== 日志 ====================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
_logger = logging.getLogger(__name__)

# ==================== 常量路径 ====================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

RUBRIC_FILE = os.path.join(OUTPUT_DIR, "rubric_output_bsmq_diff_gemini.json")
MODEL_A_FILE = ""
MODEL_B_FILE = ""
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "score_rubric_bsmq_diff_gemini.json")

# ==================== 全局参数 ====================
LLM_BASE_URL = ""
LLM_MODEL_NAME = ""
LLM_TEMPERATURE = 0.0
LLM_MAX_TOKENS = 4096
LLM_RETRIES = 10


# ==================== API Key 池 ====================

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

SYSTEM_PROMPT = """你是一位秉持绝对中立、极其严苛的--生态搜索质量评估专家。你的核心任务是：严格依据我为你提供的【专属打分量表（Rubric）】，对两个大模型生成的回答（回答A 和 回答B）进行双盲对比打分，并选出表现最好的回答。【大模型的回复结果】结构说明：
<回答说明部分>"""

USER_TEMPLATE = """\
# 🎯 评估任务 (Task)

我将为你提供一个【用户Query】、该Query的【意图剖析】，以及一套专门为该Query定制的【专属打分量表（Rubric）】。

请你仔细阅读【回答A】和【回答B】，严格按照量表中的每一个维度，对它们进行逐一评估和打分。

# ⚠️ 评估准则 (Strict Guidelines)

1. **绝对忠于量表**：你不能凭主观感觉打分。你的打分必须**严格对应**量表中每个维度的 `good_response_criteria`（加分项）和 `bad_response_criteria`（扣分项）。

2. **寻找文本证据**：在给出每个维度的评分理由时，必须引用回答A或回答B中的具体原话作为证据。

3. **严惩幻觉与常识错误**：如果某个回答触犯了量表中的 `bad_response_criteria`（如：把前置仓说成线下大卖场、承诺能买处方药等），该维度必须打极低分。

4. **打分尺度 (1-5分制)**：
   - [5分] 完美：完全契合高分标准，细节丰富且准确。
   - [4分] 优秀：基本契合高分标准，无事实错误。
   - [3分] 及格：回答平庸，既没有明显亮点，也没有触犯扣分标准。
   - [2分] 较差：存在瑕疵，部分触犯了扣分标准。
   - [1分] 极差：严重触犯扣分标准，存在致命幻觉或误导。

# 📥 输入数据 (Inputs)

**用户Query**：【{query}】

**意图剖析**：【{intent_analysis}】

**【专属打分量表（Rubric）】**：
{rubric_json}

====================
**【回答 A】**：
{response_A}

====================
**【回答 B】**：
{response_B}

# 📤 输出格式 (Output Format)

请严格输出 JSON 格式，不要包含任何 Markdown 标记或多余的解释文字：
{{
  "dimension_evaluations": [
    {{
      "dimension_name": "量表中的维度名称1",
      "reasoning_A": "【结合量表标准】回答A在这个维度的表现如何？引用了什么证据？",
      "score_A": 0,
      "reasoning_B": "【结合量表标准】回答B在这个维度的表现如何？引用了什么证据？",
      "score_B": 0
    }}
  ],
  "summary": {{
    "total_score_A": 0,
    "total_score_B": 0,
    "overall_reasoning": "综合总结两个回答的优劣势，说明为什么胜出者更好。",
    "winner": "A"
  }}
}}"""

# ==================== LLM 评分封装 ====================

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
                _logger.warning(f"[第{attempt}次] JSON解析失败，query='{query[:30]}'")
            except Exception as e:
                _logger.warning(f"[第{attempt}/{self.retries}次] 调用失败: {e}")
                if attempt < self.retries:
                    time.sleep(3)

        _logger.error(f"❌ query='{query[:30]}' 打分彻底失败，已放弃")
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


# ==================== 并发处理 ====================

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

    # 双盲：随机打乱 A 和 B 以消除位置偏差
    is_answer_A_A = random.choice([True, False])
    if is_answer_A_A:
        ans_A, ans_B = ans_answer_A, ans_answer_B
    else:
        ans_A, ans_B = ans_answer_B, ans_answer_A

    eval_result = scorer.score(query, intent, dims, ans_A, ans_B)

    # 结果解析映射回 answer_A 和 answer_B
    mapped_result = None
    if eval_result:
        mapped_result = {
            "dimension_evaluations": [],
            "summary": {}
        }

        # 重新映射维度的得分与原因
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

# ==================== 主流程 ====================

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
    # 1. 读取 Rubric 数据（BSM-Q 格式：以 query 字段作为 key）
    _logger.info(f"读取 Rubric: {rubric_file}")
    with open(rubric_file, "r", encoding="utf-8") as f:
        rubric_data = json.load(f)

    rubric_dict = {
        item.get("query"): item
        for item in rubric_data
        if item.get("query")
    }
    _logger.info(f"Rubric 共 {len(rubric_dict)} 条")

    # 2. 读取模型回答
    _logger.info(f"读取 Model answer_A 回答: {model_a_file}")
    with open(model_a_file, "r", encoding="utf-8") as f:
        res_answer_A = [json.loads(line) for line in f if line.strip()]
    dict_answer_A = {item.get("query"): item.get("final_answer", "") for item in res_answer_A if item.get("query")}

    _logger.info(f"读取 Model answer_B 回答: {model_b_file}")
    with open(model_b_file, "r", encoding="utf-8") as f:
        res_answer_B = [json.loads(line) for line in f if line.strip()]
    dict_answer_B = {item.get("query"): item.get("final_answer", "") for item in res_answer_B if item.get("query")}

    # 3. 构造合并数据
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
    _logger.info(f"匹配到含有双方回答且具有 Rubric 的有效 query 共 {len(merged_items)} 条")

    # 4. 断点续传
    existing_results = {}
    if os.path.exists(output_file):
        try:
            with open(output_file, "r", encoding="utf-8") as f:
                existing_list = json.load(f)
            for rec in existing_list:
                if rec.get("success") and rec.get("query"):
                    existing_results[rec["query"]] = rec
            _logger.info(f"断点续传：找到 {len(existing_results)} 条已成功评估的记录")
        except Exception as e:
            _logger.warning(f"读取断点结果失败: {e}")

    items_to_process = [item for item in merged_items if item["query"] not in existing_results]
    _logger.info(f"实际需处理 {len(items_to_process)} 条")

    # 5. 并发评估
    _logger.info(
        f"LLM参数: base_url={base_url}, model={model_name}, "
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
                _logger.error(f"❌ query='{item['query'][:30]}' 处理抛出异常: {e}")
                new_results.append({
                    "query": item["query"],
                    "success": False,
                    "error": str(e)
                })

            if i % 10 == 0 or i == len(items_to_process):
                elapsed = time.time() - t_start
                suc_cnt = sum(1 for r in new_results if r.get("success"))
                _logger.info(f"进度: {i}/{len(items_to_process)} | 成功: {suc_cnt} | 耗时: {elapsed:.1f}s")

                # 实时保存
                all_res = list(existing_results.values()) + new_results
                with open(output_file, "w", encoding="utf-8") as f:
                    json.dump(all_res, f, ensure_ascii=False, indent=2)

    # 6. 最终保存
    all_results = list(existing_results.values()) + new_results
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)

    suc_total = sum(1 for r in all_results if r.get("success"))
    _logger.info(f"✅ 评估任务完成！共 {len(all_results)} 条，成功 {suc_total} 条，输出至: {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BSM-Q Diff Rubric 模型双盲评估打分")
    parser.add_argument("--rubric_file", type=str, default=RUBRIC_FILE, help="BSM-Q Diff Rubric 量表 JSON 文件")
    parser.add_argument("--model_answer_A_file", type=str, default=MODEL_A_FILE, help="模型 answer_A 回答 JSONL 文件")
    parser.add_argument("--model_answer_B_file", type=str, default=MODEL_B_FILE, help="模型 answer_B 回答 JSONL 文件")
    parser.add_argument("--output", type=str, default=OUTPUT_FILE, help="输出结果保存路径")
    parser.add_argument("--base_url", type=str, default=LLM_BASE_URL, help="LLM服务地址")
    parser.add_argument("--model", type=str, default=LLM_MODEL_NAME, help="打分使用的大模型名称")
    parser.add_argument("--temperature", type=float, default=LLM_TEMPERATURE, help="LLM温度参数")
    parser.add_argument("--max_tokens", type=int, default=LLM_MAX_TOKENS, help="LLM最大输出token数")
    parser.add_argument("--retries", type=int, default=LLM_RETRIES, help="LLM失败重试次数")
    parser.add_argument("--workers", type=int, default=8, help="并发数量")
    parser.add_argument("--max_samples", type=int, default=0, help="最多评估条数（0表示全量）")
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
