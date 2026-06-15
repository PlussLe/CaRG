"""
rubric_generation_diff.py  (BSM-Q 三阶段流水线版本 · diff 输入)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
针对两个版本搜索结果存在评分差异的 query（score_diff_answer_A_vs_answer_B.json），
通过 BSM-Q 三阶段流水线生成专业打分量表（Rubric）。

BSM-Q 三阶段流水线与 rubric_generation.py 完全一致：
  Stage 1 – Branch : query -> 拆解成若干 query-specific 评价分支
  Stage 2 – Solve  : query + branches -> 每个分支生成 candidate rubric item
  Stage 3 – Merge  : query + candidate rubrics -> 去重、压缩、格式统一，得到最终 rubric

输出：

用法:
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

# ==================== 日志 ====================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
_logger = logging.getLogger(__name__)

# ==================== 常量路径 ====================

INPUT_FILE  = ""
OUTPUT_DIR  = ""
OUTPUT_FILE = ""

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


# ==================== BSM-Q Prompt ====================

BSM_Q_BRANCH_SYSTEM_PROMPT = """

你是一位资深的本地生活搜索质量评估专家。你的任务是根据用户 Query，将"如何评价一个纯文本回答是否满足该需求"这一宏大目标，拆解成若干个独立、具体的评价分支（Evaluation Branches）。

"""

BSM_Q_BRANCH_USER_TEMPLATE = """

# Task

请深度剖析给定的用户 Query，拆解出一组 Query-specific 的评价分支（Branches）。

这些分支将作为后续生成正式打分量表（Rubric）的骨架。

# Requirements

1. **独立与互斥**：每个 Branch 必须对应一个独立的评价维度，分支之间尽量不要有语义重叠。

2. **紧扣语境**：Branch 必须紧扣当前 Query 的显式需求和潜在痛点。严禁生成"相关性"、"准确性"、"是否有帮助"等放之四海而皆准的废话分支。

3. **纯文本约束**：不要包含无法通过"纯文本回答"判断的要求（例如 UI 卡片、前端按钮、图片、地图交互、线下实时排队状态等）。

4. **数量控制**：拆解出 3-8 个最核心的 Branch。

# Output Format (严格输出 JSON，不要输出任何 Markdown 标记)

{{

  "branches": [

    {{

      "id": "B1",

      "name": "简短的中文维度名",

      "description": "详细说明该分支具体考察什么，必须结合当前 Query 的具体语境。"

    }}

  ]

}}

# Input

用户 Query：【{query}】

"""

BSM_Q_SOLVE_SYSTEM_PROMPT = """

你是一位搜索评估 Rubric 生成专家。你的任务是根据用户 Query 和预先拆解好的评价分支（Branches），为每个分支生成具象化、可落地的打分标准。

"""

BSM_Q_SOLVE_USER_TEMPLATE = """

# Task

我将提供一个用户 Query，以及一组评价分支（Evaluation Branches）。

请你针对每个 Branch 生成 1 个正式的 Rubric Item，用于评价大模型针对该 Query 生成的【纯文本回答】的质量。

# Requirements

1. **来源忠实**：每个 Rubric Item 必须来源于某个 Branch，不得脱离 Branch 随意发散。

2. **具象化标准**：高分/扣分标准必须极度具象，结合当前 Query 的具体语境。严禁单独使用"相关"、"准确"等空泛词汇。

3. **纯文本约束**：标准必须是评估员仅凭阅读纯文本就能判断的，绝不能要求核实线下实时状态或前端 UI。

4. **防重叠**：尽量确保针对不同 Branch 生成的 Item 评价的是不同的错误类型。

# Output Format (严格输出 JSON，不要输出任何 Markdown 标记)

{{

  "candidate_rubrics": [

    {{

      "dimension_name": "基于 Branch 提炼的维度名",

      "good_response_criteria": "【紧扣Query】什么样的纯文本回答在该维度表现好...",

      "bad_response_criteria": "【紧扣Query】什么样的纯文本回答在该维度表现差（明确扣分点）...",

      "source_branch_ids": ["B1"]

    }}

  ]

}}

# Input

用户 Query：【{query}】

Evaluation Branches：

{branches_json}

"""

BSM_Q_MERGE_SYSTEM_PROMPT = """

你是一位顶尖的搜索评估 Rubric 归并与审核专家。

你的核心任务是对初步生成的 Candidate Rubrics 进行合并、去重、压缩，并输出最终的、符合严格格式的打分量表。

"""

BSM_Q_MERGE_USER_TEMPLATE = """

# Task

我将提供一个用户 Query，以及一组由不同分支生成的候选打分标准（Candidate Rubrics）。

请你将这些候选标准进行全局审视、合并与压缩，生成最终的 Rubric。

# Core Constraints (核心合并准则)

1. **MECE 原则（去重与合并）**：这是最重要的任务！仔细检查所有候选标准，如果发现语义重复或高度相近的维度，必须将它们合并为一个维度，绝不允许同一个错误在最终 Rubric 中被重复扣分。

2. **剔除废话**：果断删除那些过于泛化、不可落地、或违背"纯文本评估"原则的无效标准。

3. **保留核心**：不得删除 Query 中非常关键的显式约束和业务痛点。

4. **数量控制**：合并压缩后，最终的 Rubric 维度数量严格控制在 **3-8 条** 之间。

# Output Format (严格输出 JSON，必须与下方结构完全一致，不要输出多余文字)

{{

  "intent_analysis": "基于候选标准，综合简述用户的核心诉求与潜在痛点（50字以内）。",

  "rubric_dimensions": [

    {{

      "dimension_name": "合并后的最终维度名",

      "good_response_criteria": "【紧扣Query】具体的高分纯文本回答表现...",

      "bad_response_criteria": "【紧扣Query】具体的扣分纯文本回答表现...",

      "source_branch_ids": ["B1", "B2"]

    }}

  ]

}}

# Input

用户 Query：【{query}】

Candidate Rubrics：

{candidate_rubrics_json}

"""


# ==================== LLM 调用封装 ====================

class RubricGenerator:
    """调用大模型，通过 BSM-Q 三阶段流水线为单条 query 生成 Rubric"""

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

    def branch(self, query: str) -> dict | None:
        """Stage 1: 将 query 拆解为评价分支"""
        user_content = BSM_Q_BRANCH_USER_TEMPLATE.format(query=query)
        return self._call_llm(
            system_prompt=BSM_Q_BRANCH_SYSTEM_PROMPT,
            user_content=user_content,
            label=f"Branch query='{query[:30]}'",
        )

    def solve(self, query: str, branches: dict) -> dict | None:
        """Stage 2: 根据分支生成 candidate rubric items"""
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
        """Stage 3: 合并、去重、压缩为最终 rubric"""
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
        BSM-Q 三阶段流水线入口：
          Stage 1 – Branch : 拆解评价分支
          Stage 2 – Solve  : 为每个分支生成 candidate rubric
          Stage 3 – Merge  : 合并去重，输出最终 rubric
        任何阶段失败则返回 None。
        """
        # Stage 1: Branch
        branches = self.branch(query)
        if not branches:
            _logger.error(f"❌ Stage1 Branch 失败，query='{query[:30]}'")
            return None
        _logger.info(
            f"✅ Stage1 Branch 完成，共 {len(branches.get('branches', []))} 个分支，"
            f"query='{query[:30]}'"
        )

        # Stage 2: Solve
        candidate_rubrics = self.solve(query, branches)
        if not candidate_rubrics:
            _logger.error(f"❌ Stage2 Solve 失败，query='{query[:30]}'")
            return None
        _logger.info(
            f"✅ Stage2 Solve 完成，共 {len(candidate_rubrics.get('candidate_rubrics', []))} 个候选维度，"
            f"query='{query[:30]}'"
        )

        # Stage 3: Merge
        final_rubric = self.merge(query, candidate_rubrics)
        if not final_rubric:
            _logger.error(f"❌ Stage3 Merge 失败，query='{query[:30]}'")
            return None
        _logger.info(
            f"✅ Stage3 Merge 完成，最终 {len(final_rubric.get('rubric_dimensions', []))} 个维度，"
            f"query='{query[:30]}'"
        )

        return {
            "branches": branches,
            "candidate_rubrics": candidate_rubrics,
            "final_rubric": final_rubric,
        }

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
    处理单条记录（BSM-Q 三阶段流水线）。

    Args:
        item: (query_id, info_dict)
        generator: RubricGenerator 实例

    Returns:
        处理结果 dict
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
        "pipeline_result": result,  # 包含 branches / candidate_rubrics / final_rubric
    }


# ==================== 保存格式 ====================

def _flatten_record(record: dict) -> dict:
    """
    压平为最终保存格式：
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
    # ---------- 加载输入数据（score_diff JSON）----------
    _logger.info(f"加载输入数据: {input_file}")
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
    _logger.info(f"共 {len(items)} 条待处理")

    # ---------- 断点续传：读取已有输出 ----------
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
            _logger.info(f"断点续传：已找到 {len(existing_results)} 条成功记录，跳过重复处理")
        except Exception as e:
            _logger.warning(f"读取已有结果失败，将从头开始: {e}")

    # ---------- 过滤已处理成功的条目 ----------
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
                    f"进度: {i}/{len(items_to_process)} | 成功: {success_count} | 耗时: {elapsed:.1f}s"
                )
                # 每 50 条中间保存一次
                _save_results(
                    output_file,
                    list(existing_results.values()) + new_results,
                    items,
                )

    # ---------- 最终保存 ----------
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
    parser = argparse.ArgumentParser(
        description="Query BSM-Q Rubric 生成器（三阶段流水线 · diff 输入版）"
    )
    parser.add_argument(
        "--input",
        type=str,
        default=INPUT_FILE,
        help="输入 JSON 文件（score_diff_*.json 格式，包含 query 字段的数组）",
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
    parser.add_argument("--temperature", type=float, default=0.6,  help="温度参数")
    parser.add_argument("--max_tokens",  type=int,   default=4096, help="最大 token 数")
    parser.add_argument("--workers",     type=int,   default=8,    help="并发线程数")
    parser.add_argument("--retries",     type=int,   default=20,   help="失败重试次数")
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
