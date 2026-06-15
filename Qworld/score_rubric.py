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

RUBRIC_FILE = ""
MODEL_A_FILE = ""
MODEL_B_FILE = ""
OUTPUT_FILE = os.path.join("", "score_rubric_qworld_diff_gemini_v2.json")

# ==================== 全局参数 ====================
LLM_BASE_URL = ""
LLM_MODEL_NAME = ""
LLM_TEMPERATURE = 0.0
LLM_MAX_TOKENS = 16384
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
<模型回答说明>"""

# USER_TEMPLATE 使用 % 占位符拼接，避免 rubric_json 中的花括号被 str.format() 误解析
_USER_TEMPLATE_PARTS = (
    """# 🎯 评估任务 (Task)

我将为你提供一个【用户Query】、该Query的【意图剖析】，以及一套专门为该Query定制的【专属打分量表（Rubric）】。

请你仔细阅读【回答A】和【回答B】，严格按照量表中的每一个维度，对它们进行逐一评估和打分。

# ⚠️ 评估准则 (Strict Guidelines)

1. **绝对忠于量表**：你不能凭主观感觉打分。你的打分必须**严格对应**量表中每条 `criterion`（评估标准）及其对应的 `points`（满分）。

2. **寻找文本证据**：在给出每个维度的评分理由时，必须引用回答A或回答B中的具体原话作为证据。

3. **严惩幻觉与常识错误**：如果某个回答违反了量表中的评估标准，该条目得分应大幅扣减。

4. **打分尺度（按比例）**：每条 criterion 有对应的 `points` 满分值，请按 0～满分 区间给分：
   - 满分：完全满足该条标准，表现完美。
   - 0分：完全不满足，存在致命错误或遗漏。
   - 中间分：按满足程度线性给分。

# 📥 输入数据 (Inputs)

**用户Query**：【""",
    # slot: query
    """】

**意图剖析**：【""",
    # slot: intent_analysis
    """】

**【专属打分量表（Rubric）】**（每条含标准描述 `criterion`、满分 `points`、制定理由 `reasoning`）：
""",
    # slot: rubric_json
    """\n
====================
**【回答 A】**：
""",
    # slot: response_A
    """\n
====================
**【回答 B】**：
""",
    # slot: response_B
    """\n
# 📤 输出格式 (Output Format)

请严格输出合法的 JSON，**不要**包含任何 Markdown 代码块标记（如 ```json）或多余的解释文字，直接以 `{` 开头、`}` 结尾：
{
  "dimension_evaluations": [
    {
      "criterion": "量表中的评估标准原文",
      "max_points": 0,
      "reasoning_A": "【结合该条标准】回答A的表现，引用具体原话作为证据。",
      "score_A": 0,
      "reasoning_B": "【结合该条标准】回答B的表现，引用具体原话作为证据。",
      "score_B": 0
    }
  ],
  "summary": {
    "total_score_A": 0,
    "total_score_B": 0,
    "overall_reasoning": "综合总结两个回答的优劣势，说明为什么胜出者更好。",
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
    """拼接 User Prompt，避免 rubric_json 中花括号被 str.format() 误解析。"""
    parts = _USER_TEMPLATE_PARTS
    return (
        parts[0] + query
        + parts[1] + intent_analysis
        + parts[2] + rubric_json
        + parts[3] + response_A
        + parts[4] + response_B
        + parts[5]
    )

# ==================== LLM 评分封装 ====================

class RubricScorer:
    def __init__(
        self,
        base_url: str = LLM_BASE_URL,
        model: str = LLM_MODEL_NAME,
        temperature: float = LLM_TEMPERATURE,  # 评分任务推荐较低温度以保证一致性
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
                _logger.warning(f"[第{attempt}次] JSON解析失败，query='{query[:30]}'")
            except Exception as e:
                _logger.warning(f"[第{attempt}/{self.retries}次] 调用失败: {e}")
                if attempt < self.retries:
                    time.sleep(3)

        _logger.error(f"❌ query='{query[:30]}' 打分彻底失败，已放弃")
        return None

    @staticmethod
    def _safe_extract_json(text: str) -> dict | None:
        """从模型输出中提取合法 JSON，兼容多种 markdown 包裹格式和截断情况。"""
        if not text:
            return None
        text = text.strip()

        # 1. 剥离 markdown 代码块（支持多行、嵌套情况）
        text = re.sub(r"^```(?:json)?[\s]*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"[\s]*```$", "", text, flags=re.IGNORECASE)
        text = text.strip()

        # 2. 直接解析
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        # 3. 提取最外层 { ... }（贪婪匹配，从第一个 { 到最后一个 }）
        candidate = None
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            candidate = text[start:end + 1]
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                pass

        # 4. 尝试修复常见截断：补全缺失的 ] 和 }
        if candidate is None:
            candidate = text[text.find("{"):] if "{" in text else text
        for suffix in ["}", "]", "}]", "}]}", "}]}}", "\"}}",  "]}}"]:
            try:
                return json.loads(candidate + suffix)
            except Exception:
                pass

        # 5. 正则兜底：贪婪匹配任意 {...} 块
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

    # Qworld 格式：final_criteria 列表，无 intent_analysis
    intent = ""
    dims = rubric_info.get("final_criteria", [])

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

        # 重新映射维度的得分与原因（Qworld 用 criterion 替代 dimension_name）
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
    # 1. 读取 Rubric 数据
    _logger.info(f"读取 Rubric: {rubric_file}")
    with open(rubric_file, "r", encoding="utf-8") as f:
        rubric_data = json.load(f)

    # Qworld diff 格式：用 question 字段作为 key（对应模型回答中的 query 字段）
    rubric_dict = {item.get("question"): item for item in rubric_data if item.get("question")}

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

    _logger.info("✅ 评估任务完成！")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Rubric 模型双盲评估打分")
    parser.add_argument("--rubric_file", type=str, default=RUBRIC_FILE, help="Rubric 量表 JSON 文件")
    parser.add_argument("--model_answer_A_file", type=str, default=MODEL_A_FILE, help="模型 answer_A 回答 JSONL 文件")
    parser.add_argument("--model_answer_B_file", type=str, default=MODEL_B_FILE, help="模型 answer_B 回答 JSONL 文件")
    parser.add_argument("--output", type=str, default=OUTPUT_FILE, help="输出结果保存路径")
    parser.add_argument("--base_url", type=str, default=LLM_BASE_URL, help="LLM服务地址")
    parser.add_argument("--model", type=str, default=LLM_MODEL_NAME, help="打分使用的大模型名称")
    parser.add_argument("--temperature", type=float, default=LLM_TEMPERATURE, help="LLM温度参数")
    parser.add_argument("--max_tokens", type=int, default=LLM_MAX_TOKENS, help="LLM最大输出token数")
    parser.add_argument("--retries", type=int, default=LLM_RETRIES, help="LLM失败重试次数")
    parser.add_argument("--workers", type=int, default=8, help="并发数量")
    parser.add_argument("--max_samples", type=int, default=0, help="最多评估条数")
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
