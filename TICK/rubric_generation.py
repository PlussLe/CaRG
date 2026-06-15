"""
rubric_generation.py  (TICK-Q Step 1 仅 Checklist 版本)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
针对 sampled_query_ids.json 中的每条 query，仅执行 Step 1 生成 Checklist Questions。

  Step 1 – Checklist 生成 : 根据 Query 生成 4-8 个可判定的 Yes/No 问题

输入：
  data/sampled_query_ids.json

输出：
  output/rubric_output_tickq.json

用法:
    python rubric_generation.py
    python rubric_generation.py --workers 8 --max_samples 100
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

# ==================== 日志 ====================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
_logger = logging.getLogger(__name__)

# ==================== 常量路径 ====================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = ""

INPUT_FILE = ""
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "rubric_output_tickq.json")

# ==================== API Key 池 ====================

_env_keys = [
    k.strip()
    for k in os.environ.get("AIGC_API_KEYS", "").split(",")
    if k.strip()
]

API_KEYS = _env_keys or [
]


def pick_api_key() -> str:
    """从 API_KEYS 列表中随机取一个 key 返回。"""
    return random.choice(API_KEYS)


# ==================== Prompt ====================

SYSTEM_PROMPT = "你是一位资深的--搜索质量评估专家。你的核心任务是为特定的用户搜索词（Query）制定一套专业的打分量表（Rubric），用于评估大模型或搜索系统给出的【纯文本】最终回答/结果页的质量。"

USER_TEMPLATE = """\
# Task

请严格按照以下步骤，完成打分量表的制定：

**Step 1: 深度意图解构与场景推演**
- 剖析【用户Query】的显式需求（字面要找什么）与隐式需求（背后有什么潜在担忧或特定偏好）。
- 推演用户当下的消费场景（如：是即时解馋、周末聚餐，还是外地旅游打卡？），并识别该 Query 是否存在易错点（如错别字、易混淆的山寨品牌等）。

**Step 2: 核心评估维度的提炼**
- 结合 Step 1 的意图分析，调动你的本地生活业务常识，发散并提炼出决定该 Query 回答质量好坏的 **3-8 个**核心评估维度。

**Step 3: 制定具象化的正负向打分标准**
- 为你提炼出的每一个维度，撰写极具针对性的正向（高分）和负向（扣分）评估标准。
- 高分标准需描绘出大模型应如何通过文本完美解决用户痛点；扣分标准需精准预判大模型容易犯的错（如生硬拆词、常识错误、废话堆砌等）。

# ⚠️ 评估准则

1. **评估对象是纯文本**：你制定的标准必须是评估员仅凭阅读大模型生成的文本就能直接判断的。不能要求评估员去核实线下的实时状态（如当前排队人数、菜品是否售罄），也不能要求大模型具备前端UI能力（如地图卡片、一键导航）。

2. **维度之间不能重叠**：提炼的维度必须各司其职（符合 MECE 原则），同一个错误只能在一个维度里被扣分，绝不允许出现逻辑交叉。

3. **打分标准要具体**：好的标准要紧扣Query语境，坏的标准要指出大模型真实容易犯的错（如答非所问、地址幻觉、缺乏关键决策信息），拒绝放之四海而皆准的废话。

# Output Format (严格输出 JSON，不要输出任何 Markdown 标记或多余文字)

{{
  "intent_analysis": "简述用户的核心诉求与潜在痛点（50字以内）。",
  "rubric_dimensions": [
    {{
      "dimension_name": "提炼的维度名称",
      "good_response_criteria": "【紧扣Query】具体的高分纯文本回答表现...",
      "bad_response_criteria": "【紧扣Query】具体的扣分纯文本回答表现..."
    }}
  ]
}}

# Input

用户Query：【{query}】
所属类目：【{category}】"""


# ==================== TICK-Q Prompt ====================

TICK_Q_CHECKLIST_SYSTEM_PROMPT = """

你是一位严谨的搜索质量评估标准设计专家。你的任务是根据用户 Query，生成一组用于评价大模型/智能搜索系统【纯文本回答】质量的 Checklist Questions。

这些 Checklist Questions 后续会被转换成正式的打分量表，因此必须具体、可客观判定、且极度贴合当前 Query 的语境。

"""


TICK_Q_CHECKLIST_USER_TEMPLATE = """

# Task



请根据给定的用户 Query，生成一组 Checklist Questions，用于判断一个【纯文本推荐、商户列表或综合解答】是否完美满足了该 Query。



# Requirements



1. **Yes/No 格式**：每个问题必须是可以用"Yes"或"No"明确回答的疑问句（以"回答是否..."开头）。

2. **单一维度**：每个问题只考察一个独立维度，避免把多个要求缝合在一起（符合 MECE 原则）。

3. **紧扣语境**：问题必须紧扣当前 Query 的显式需求和潜在痛点，不要生成"回答是否相关"、"回答是否有帮助"等放之四海而皆准的废话。

4. **O2O 场景覆盖**：优先覆盖本地生活搜索的关键维度，例如：

   - 品类/服务/品牌匹配度

   - 地点/距离/商圈/城市约束

   - 场景与人群适配度

   - 商户质量与避坑（如防撤柜、防山寨）

   - 线下寻址辅助（如交通、具体位置）

5. **纯文本约束**：绝不能要求评估员去核实纯文本之外的信息（如线下实时库存、排队状态），也不能要求回答包含前端 UI（如可点击的按钮、地图卡片、实拍图）。

6. **数量限制**：生成 4-8 个最核心的问题。



# Output Format (严格输出 JSON，不要输出任何 Markdown 标记)



{{

  "checklist_questions": [

    {{

      "id": "C1",

      "question": "回答是否明确指出了...？",

      "focus": "该问题关注的评价维度（如：品牌一致性、地址准确度）"

    }}

  ]

}}



# Input



用户 Query：【{query}】

"""

TICK_Q_MATERIALIZE_SYSTEM_PROMPT = """

你是一位顶尖的搜索评估 Rubric 改写专家。你的任务是把 Checklist Questions 严谨地改写成正式的打分量表（Rubric）。

你只能基于给定的 Checklist 进行格式化、具象化和正负向拆解，绝不允许凭空捏造 Checklist 中不存在的评价维度。

"""


TICK_Q_MATERIALIZE_USER_TEMPLATE = """

# Task



我将提供一个用户 Query，以及一组根据该 Query 生成的 Checklist Questions。

请你把每个 Checklist Question 改写成正式的 Rubric 维度，用于评价大模型针对该 Query 生成的【纯文本回答】的质量。



# Core Constraints (核心约束)



1. **绝对忠实**：不得新增 Checklist 中没有的评价维度；不得删除 Checklist 中的重要约束。

2. **正负向拆解**：

   - Checklist 回答为 "Yes" 的表现，应改写为 `good_response_criteria`（高分标准）。

   - Checklist 回答为 "No" 的表现，应改写为 `bad_response_criteria`（扣分标准）。

3. **具象化**：你可以把 Checklist 中过于抽象的表达改写得更具体（例如结合 Query 补充具体的错误例子），但不能引入 Query 中没有依据的新业务要求。

4. **防重叠**：可以合并语义高度重复的 Checklist，确保最终生成的维度各司其职。



# Output Format (严格输出 JSON，不要输出任何 Markdown 标记)



{{

  "intent_analysis": "简述用户的核心诉求与潜在痛点（50字以内，可基于 Checklist 综合推演）。",

  "rubric_dimensions": [

    {{

      "dimension_name": "简短的中文维度名（基于 Checklist 的 focus）",

      "good_response_criteria": "【紧扣Query】具体的高分纯文本回答表现（对应 Yes）...",

      "bad_response_criteria": "【紧扣Query】具体的扣分纯文本回答表现（对应 No，指出具体易犯的错误）...",

      "source_checklist_ids": ["C1", "C2"]

    }}

  ]

}}



# Input



用户 Query：【{query}】



Checklist Questions：

{checklist_questions_json}

"""

TICK_Q_FAITHFULNESS_CHECK_SYSTEM_PROMPT = """

你是一位严苛的逻辑审计专家。你的任务是校验生成的 Rubric Items 是否绝对忠实于原始的 Checklist Questions。

"""


TICK_Q_FAITHFULNESS_CHECK_USER_TEMPLATE = """

# Task



请逐一审查 Rubric Items，判断它们是否引入了原始 Checklist Questions 中根本不存在的"新评价维度"或"新业务约束"。



# 判定规则



1. **允许的改写 (Pass)**：将 Checklist 中的抽象概念具象化（例如 Checklist 提到"是否匹配品类"，Rubric 举例"如推荐了非餐饮店则扣分"），属于合理改写。

2. **违规的捏造 (Fail)**：Rubric 提出了 Checklist 中完全没有提及的考核点（例如 Checklist 只问了地址是否准确，Rubric 却要求评估"是否提供了停车优惠信息"）。



# Output Format (严格输出 JSON，不要输出任何 Markdown 标记)



{{

  "audit_results": [

    {{

      "dimension_name": "Rubric中的维度名称",

      "is_faithful": true, // 或 false

      "reasoning": "简要说明判定理由。如果为 false，必须明确指出哪个要求是无中生有的。",

      "source_checklist_ids": ["C1"]

    }}

  ],

  "overall_pass": true // 只有当所有维度都为 true 时才为 true

}}



# Input



用户 Query：【{query}】



原始 Checklist Questions：

{checklist_questions_json}



生成的 Rubric Items：

{rubric_items_json}

"""


# ==================== LLM 调用封装 ====================

class RubricGenerator:
    """调用大模型，通过 TICK-Q 三步流水线为单条 query 生成 Rubric"""

    def __init__(
        self,
        base_url: str = "",
        model: str = "",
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
        """通用 LLM 调用，带重试逻辑，返回解析后的 dict 或 None。"""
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
                    f"[{label} 第{attempt}次] JSON解析失败，原始: {raw[:200]}"
                )
            except Exception as e:
                _logger.warning(f"[{label} 第{attempt}/{self.retries}次] 调用失败: {e}")
                if attempt < self.retries:
                    time.sleep(5)
        _logger.error(f"❌ [{label}] 彻底失败，已放弃")
        return None

    def generate_checklist(self, query: str) -> dict | None:
        """Step 1: 生成 Checklist Questions"""
        user_content = TICK_Q_CHECKLIST_USER_TEMPLATE.format(query=query)
        return self._call_llm(
            system_prompt=TICK_Q_CHECKLIST_SYSTEM_PROMPT,
            user_content=user_content,
            label=f"Checklist query='{query[:30]}'",
        )

    def generate(
        self,
        query: str,
        category: str = "",
    ) -> dict | None:
        """
        仅执行 Step 1：生成 Checklist Questions。
        返回包含 checklist 的 dict，失败则返回 None。
        """
        checklist = self.generate_checklist(query)
        if not checklist:
            _logger.error(f"❌ Step1 Checklist 失败，query='{query[:30]}'")
            return None
        return {"checklist": checklist}

    @staticmethod
    def _safe_extract_json(text: str) -> dict | None:
        """从模型输出中安全提取 JSON 对象"""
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


# ==================== 并发处理 ====================

def process_single(
    item: tuple[str, dict],
    generator: RubricGenerator,
) -> dict:
    """
    处理单条记录（仅 Step 1 Checklist）。

    Args:
        item: (query_id, info_dict)
        generator: RubricGenerator 实例

    Returns:
        处理结果 dict
    """
    query_id, info = item
    keyword = info.get("keyword", "")
    first_cate = info.get("first_cate", "")

    result = generator.generate(query=keyword)

    return {
        "query_id": query_id,
        "keyword": keyword,
        "first_cate": first_cate,
        "second_cate": info.get("second_cate", ""),
        "third_cate": info.get("third_cate", ""),
        "success": result is not None,
        "pipeline_result": result,  # 包含 checklist
    }


# ==================== 保存格式 ====================

def _flatten_record(record: dict) -> dict:
    """
    压平为最终保存格式，仅保留 checklist：
    {
        "query_id": ...,
        "query": ...,
        "first_cate": ...,
        "checklist_questions": [...]
    }
    """
    pipeline = record.get("pipeline_result") or {}
    checklist = pipeline.get("checklist") or {}

    return {
        "query_id": record.get("query_id", ""),
        "query": record.get("keyword", ""),
        "first_cate": record.get("first_cate", ""),
        "checklist_questions": checklist.get("checklist_questions", []),
    }


def _save_results(
    output_file: str,
    results: list[dict],
    original_items: list[tuple],
) -> None:
    """
    按原始输入顺序对结果排序后，压平为简洁格式保存到文件。
    只保存成功的条目。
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


# ==================== 主流程 ====================

def run(
    input_file: str = INPUT_FILE,
    output_file: str = OUTPUT_FILE,
    base_url: str = "",
    model: str = "",
    temperature: float = 0.6,
    max_tokens: int = 8192,
    workers: int = 8,
    retries: int = 20,
    max_samples: int = 200,
):
    # 加载输入数据
    _logger.info(f"加载输入数据: {input_file}")
    with open(input_file, "r", encoding="utf-8") as f:
        data: dict = json.load(f)

    items = list(data.items())
    if max_samples > 0:
        items = items[:max_samples]
    _logger.info(f"共 {len(items)} 条待处理")

    # 断点续传：读取已有输出
    existing_results: dict[str, dict] = {}
    if os.path.exists(output_file):
        try:
            with open(output_file, "r", encoding="utf-8") as f:
                existing_list = json.load(f)
            for rec in existing_list:
                qid = rec.get("query_id")
                if qid:
                    existing_results[qid] = {
                        "query_id": qid,
                        "keyword": rec.get("query", ""),
                        "first_cate": rec.get("first_cate", ""),
                        "success": True,
                        "pipeline_result": {
                            "checklist": {"checklist_questions": rec.get("checklist_questions", [])},
                        },
                    }
            _logger.info(f"断点续传：已找到 {len(existing_results)} 条成功记录，跳过重复处理")
        except Exception as e:
            _logger.warning(f"读取已有结果失败，将从头开始: {e}")

    # 过滤已处理成功的条目
    items_to_process = [
        (qid, info) for qid, info in items if qid not in existing_results
    ]
    _logger.info(f"实际需要处理: {len(items_to_process)} 条")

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
                _logger.error(f"❌ query_id={item[0]} 处理异常: {e}")
                new_results.append({
                    "query_id": item[0],
                    "keyword": item[1].get("keyword", ""),
                    "first_cate": item[1].get("first_cate", ""),
                    "success": False,
                    "pipeline_result": None,
                    "error": str(e),
                })

            if i % 50 == 0 or i == len(items_to_process):
                elapsed = time.time() - t_start
                success_count = sum(1 for r in new_results if r.get("success"))
                _logger.info(
                    f"进度: {i}/{len(items_to_process)} | 成功: {success_count} | 耗时: {elapsed:.1f}s"
                )
                # 每 50 条中间保存一次
                _save_results(
                    output_file,
                    list(existing_results.values()) + new_results,
                    items,
                )

    # 最终保存
    all_results = list(existing_results.values()) + new_results
    _save_results(output_file, all_results, items)

    total_elapsed = time.time() - t_start
    success_count = sum(1 for r in all_results if r.get("success"))
    _logger.info(
        f"✅ 完成！总计: {len(all_results)} | 成功: {success_count} | "
        f"失败: {len(all_results) - success_count} | 耗时: {total_elapsed:.1f}s"
    )
    _logger.info(f"结果已保存至: {output_file}")


# ==================== 主入口 ====================

def main():
    parser = argparse.ArgumentParser(description=" TICK-Q Checklist 生成器（仅 Step 1）")
    parser.add_argument(
        "--input",
        type=str,
        default=INPUT_FILE,
        help="输入 JSON 文件（sampled_query_ids.json 格式）",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=OUTPUT_FILE,
        help="输出 JSON 文件路径",
    )
    parser.add_argument(
        "--api_key",
        type=str,
        default=None,
        help="（可选）指定单个 API Key；不传则从内置 API_KEYS 列表随机选取",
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
        help="模型名称",
    )
    parser.add_argument("--temperature", type=float, default=0.6, help="温度参数")
    parser.add_argument("--max_tokens", type=int, default=4096, help="最大 token 数")
    parser.add_argument("--workers", type=int, default=8, help="并发线程数")
    parser.add_argument("--retries", type=int, default=20, help="失败重试次数")
    parser.add_argument(
        "--max_samples",
        type=int,
        default=0,
        help="最多处理多少条（0 表示全部）",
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
