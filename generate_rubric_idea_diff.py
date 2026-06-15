"""
generate_rubric_idea_v2.py
~~~~~~~~~~~~~~~~~~~~~~~~~~
针对 sampled_query_ids.json 中的每条 query，从预定义的【通用候选池】与
【类目专属候选池】中挑选维度，调用大模型生成专业的打分量表（Rubric）。

与 generate_rubric.py（纯 Query 版）的区别：
  - 提供结构化的维度候选池，LLM 必须从中选题，dimension_name 与候选池名称一字不差。
  - 通用池对所有 query 相同；专属池按 first_cate 匹配，若类目无对应则为空。

输入：
  data/sampled_query_ids.json                  -- query 基础信息
  data/common_cluster_main_round_2.json        -- 通用维度候选池（list）
  data/specific_cluster_main_round_2.json      -- 类目专属维度候选池（dict，key=first_cate）

输出：
  output/rubric_idea_v2_output.json

用法:
    python generate_rubric_idea_v2.py
    python generate_rubric_idea_v2.py --workers 8 --max_samples 100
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
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

INPUT_FILE        = ""
CATE_FILE         = ""
COMMON_POOL_FILE  = os.path.join(DATA_DIR, "common_cluster_main_round_2.json")
SPECIFIC_POOL_FILE = os.path.join(DATA_DIR, "specific_cluster_main_round_2.json")
OUTPUT_FILE       = os.path.join(OUTPUT_DIR, "rubric_idea_diff_output_gemini.json")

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


SYSTEM_PROMPT = """你是一位资深的--搜索质量评估专家。你的核心任务是为特定的用户搜索词（Query）制定一套专业的打分量表（Rubric），用于评估大模型或搜索系统给出的【纯文本】最终回答/结果页的质量。"""

USER_TEMPLATE = """\
# Background

为了帮助你构建最专业、最贴合业务场景的打分量表，我为你提供了两套【评估维度候选池】作为你的“灵感知识库”：

1. **【通用候选池】（基础体验底座）**：
   - **内涵**：代表了用户在本地生活全平台搜索时，通用的基础关注点与体验底线。
   - **作用**：涵盖了诸如 LBS 空间距离匹配、营业状态准确性、意图语义对齐、评价真实性等维度，用于保障大模型给出的推荐“找得准、不跑空、信息真”。

2. **【类目专属候选池】（垂直业务深度）**：
   - **内涵**：代表了当前 Query 所属的特定垂直类目下，特有的业务痛点与消费者心理。
   - **作用**：例如美食类目的“口味正宗度/计价透明度”、酒店类目的“卫生条件/设施完备度”等，用于保障大模型给出的推荐“懂行规、避暗坑、有深度”。

这两套候选池为你提供了评估方向的全景图，是你制定最终打分标准的灵感来源与参考基准。

# Task

请严格按照以下步骤，完成打分量表的制定：

**Step 1: 深度意图解构与场景推演**
- 剖析【用户Query】的显式需求（字面要找什么）与隐式需求（背后有什么潜在担忧或特定偏好）。
- 推演用户当下的消费场景（如：是即时解馋、周末聚餐，还是外地旅游打卡？），并识别该 Query 是否存在易错点（如错别字、易混淆的山寨品牌等）。

**Step 2: 核心评估维度的提炼与重组**
- 结合 Step 1 的意图分析，审视我提供的两套【候选池】。
- 提炼出决定该 Query 回答质量好坏的 **3-8 个**核心评估维度。
- **操作指引**：你可以直接选用候选池中极度契合的维度；也可以将候选池中的维度进行微调，使其更贴合当前 Query；如果 Query 极其特殊，你甚至可以跳出候选池，自行总结提炼出全新的评估维度。

**Step 3: 制定具象化的正负向打分标准**
- 为你提炼出的每一个维度，撰写极具针对性的正向（高分）和负向（扣分）评估标准。
- 高分标准需描绘出大模型应如何通过文本完美解决用户痛点；扣分标准需精准预判大模型容易犯的错（如生硬拆词、常识错误、废话堆砌等）。

# ⚠️ 评估准则

1. **参考候选池灵活发散**：候选池为你提供了评估方向的灵感参考。你可以直接使用候选池中的维度名称，也可以根据当前 Query 的特殊语境，自行提炼、修改或组合出更贴切的维度名称，无需被候选池死死限制。

2. **评估对象是纯文本**：你制定的标准必须是评估员仅凭阅读大模型生成的文本就能直接判断的。不能要求评估员去核实线下的实时状态（如当前排队人数、菜品是否售罄），也不能要求大模型具备前端UI能力（如地图卡片、一键导航）。

3. **维度之间不能重叠**：挑选或提炼的维度必须各司其职（符合 MECE 原则），同一个错误只能在一个维度里被扣分，绝不允许出现逻辑交叉。

4. **打分标准要具体**：好的标准要紧扣Query语境，坏的标准要指出大模型真实容易犯的错（如答非所问、地址幻觉、缺乏关键决策信息），拒绝放之四海而皆准的废话。

# Output Format (严格输出 JSON，不要输出任何 Markdown 标记或多余文字)

{{
  "intent_analysis": "简述用户的核心诉求与潜在痛点（50字以内）。",
  "rubric_dimensions": [
    {{
      "dimension_name": "挑选或自行提炼的维度名称",
      "good_response_criteria": "【紧扣Query】具体的高分纯文本回答表现...",
      "bad_response_criteria": "【紧扣Query】具体的扣分纯文本回答表现..."
    }}
  ]
}}

# Input

用户Query：【{query}】

【通用候选池】（覆盖基础评估方向，供灵感参考）：
{common_pool_json}

【类目专属候选池】（覆盖【{category}】类目特有评估方向，供灵感参考）：
{category_pool_json}"""


# ==================== 候选池加载 ====================

def load_pools(
    common_pool_file: str,
    specific_pool_file: str,
) -> tuple[list[dict], dict[str, list[dict]]]:
    """
    加载通用候选池与类目专属候选池。

    Returns:
        common_pool: 通用候选池列表
        specific_pool_index: dict[first_cate -> 专属候选池列表]
    """
    with open(common_pool_file, "r", encoding="utf-8") as f:
        common_pool: list[dict] = json.load(f)
    _logger.info(f"通用候选池加载完成，共 {len(common_pool)} 条维度")

    with open(specific_pool_file, "r", encoding="utf-8") as f:
        specific_pool_index: dict[str, list[dict]] = json.load(f)
    _logger.info(f"专属候选池加载完成，共 {len(specific_pool_index)} 个类目")

    return common_pool, specific_pool_index


def format_pool_for_prompt(pool: list[dict]) -> str:
    """
    将候选池列表格式化为 JSON 字符串（仅含 standard_name 与 standard_definition）。
    """
    if not pool:
        return "（暂无）"
    simplified = [
        {
            "name": item.get("standard_name", ""),
            "definition": item.get("standard_definition", ""),
        }
        for item in pool
    ]
    return json.dumps(simplified, ensure_ascii=False, indent=2)


# ==================== LLM 调用封装 ====================

class RubricGenerator:
    """调用大模型为单条 query 生成 Rubric（候选池约束版）"""

    def __init__(
        self,
        base_url: str = "",
        model: str = "gemini-3.1-pro-preview",
        temperature: float = 0.6,
        max_tokens: int = 4096,
        retries: int = 20,
    ):
        self.base_url = base_url
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.retries = retries

    def generate(
        self,
        query: str,
        category: str,
        common_pool: list[dict],
        category_pool: list[dict],
    ) -> dict | None:
        """
        为单条 query 生成 Rubric。

        Args:
            query: 用户搜索词
            category: first_cate 类目名称
            common_pool: 通用候选池列表
            category_pool: 类目专属候选池列表（可为空列表）

        Returns:
            解析后的 dict（含 intent_analysis + rubric_dimensions），或 None（失败）
        """
        common_pool_str   = format_pool_for_prompt(common_pool)
        category_pool_str = format_pool_for_prompt(category_pool)
        category_label    = category if category else "通用"

        user_content = USER_TEMPLATE.format(
            query=query,
            category=category_label,
            common_pool_json=common_pool_str,
            category_pool_json=category_pool_str,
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
                    f"[第{attempt}次] JSON解析失败，query='{query[:30]}', 原始: {raw[:200]}"
                )
            except Exception as e:
                _logger.warning(f"[第{attempt}/{self.retries}次] 调用失败: {e}")
                if attempt < self.retries:
                    time.sleep(5)

        _logger.error(f"❌ query='{query[:30]}' 彻底失败，已放弃")
        return None

    @staticmethod
    def _safe_extract_json(text: str) -> dict | None:
        """从模型输出中安全提取 JSON 对象"""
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
    item: tuple[str, dict],
    generator: RubricGenerator,
    common_pool: list[dict],
    specific_pool_index: dict[str, list[dict]],
) -> dict:
    """
    处理单条记录。

    Args:
        item: (query_id, info_dict)
        generator: RubricGenerator 实例
        common_pool: 通用候选池列表
        specific_pool_index: dict[first_cate -> 专属候选池列表]

    Returns:
        处理结果 dict
    """
    query_id   = item[0]
    info       = item[1]
    keyword    = info.get("keyword", "")
    first_cate = info.get("first_cate", "")

    # 获取类目专属候选池（无对应类目则为空列表）
    category_pool = specific_pool_index.get(first_cate, [])

    result = generator.generate(
        query=keyword,
        category=first_cate,
        common_pool=common_pool,
        category_pool=category_pool,
    )

    return {
        "query_id":   query_id,
        "keyword":    keyword,
        "first_cate": first_cate,
        "second_cate": info.get("second_cate", ""),
        "third_cate":  info.get("third_cate", ""),
        "success":    result is not None,
        "rubric":     result,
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
        "rubric_dimensions": [
            {
                "dimension_name": ...,
                "good_response_criteria": ...,
                "bad_response_criteria": ...
            },
            ...
        ]
    }
    """
    rubric = record.get("rubric") or {}
    return {
        "query_id":    record.get("query_id", ""),
        "query":       record.get("keyword", ""),
        "first_cate":  record.get("first_cate", ""),
        "intent_analysis": rubric.get("intent_analysis", ""),
        "rubric_dimensions": [
            {
                "dimension_name":        d.get("dimension_name", ""),
                "good_response_criteria": d.get("good_response_criteria", ""),
                "bad_response_criteria":  d.get("bad_response_criteria", ""),
            }
            for d in rubric.get("rubric_dimensions", [])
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
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(flattened, f, ensure_ascii=False, indent=2)


# ==================== 主流程 ====================

def run(
    input_file: str         = INPUT_FILE,
    cate_file: str          = CATE_FILE,
    common_pool_file: str   = COMMON_POOL_FILE,
    specific_pool_file: str = SPECIFIC_POOL_FILE,
    output_file: str        = OUTPUT_FILE,
    base_url: str           = "",
    model: str              = "gemini-3.1-pro-preview",
    temperature: float      = 0.6,
    max_tokens: int         = 4096,
    workers: int            = 8,
    retries: int            = 20,
    max_samples: int        = 0,
):
    # 加载候选池
    common_pool, specific_pool_index = load_pools(common_pool_file, specific_pool_file)

    # 加载类目映射
    cate_map = {}
    if os.path.exists(cate_file):
        with open(cate_file, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip(): continue
                record = json.loads(line.strip())
                if "userinput_1" in record:
                    cate_map[record["userinput_1"]] = record.get("llm_category", "")
    _logger.info(f"加载类目映射完成，共 {len(cate_map)} 条")

    # 加载输入数据
    _logger.info(f"加载输入数据: {input_file}")
    with open(input_file, "r", encoding="utf-8") as f:
        diff_data = json.load(f)

    items = []
    for idx, item in enumerate(diff_data):
        query = item.get("query", "")
        if not query: continue
        items.append((str(idx), {
            "keyword": query,
            "first_cate": cate_map.get(query, ""),
            "second_cate": "",
            "third_cate": ""
        }))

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
                        "query_id":  qid,
                        "keyword":   rec.get("query", ""),
                        "first_cate": rec.get("first_cate", ""),
                        "success":   True,
                        "rubric": {
                            "intent_analysis": rec.get("intent_analysis", ""),
                            "rubric_dimensions": rec.get("rubric_dimensions", []),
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
            executor.submit(
                process_single,
                item,
                generator,
                common_pool,
                specific_pool_index,
            ): item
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
                    "query_id":   item[0],
                    "keyword":    item[1].get("keyword", ""),
                    "first_cate": item[1].get("first_cate", ""),
                    "success":    False,
                    "rubric":     None,
                    "error":      str(e),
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
    parser = argparse.ArgumentParser(description=" Rubric 生成器（候选池约束版）")
    parser.add_argument(
        "--input",
        type=str,
        default=INPUT_FILE,
        help="输入 JSON 文件（包含 query 字段的数组）",
    )
    parser.add_argument(
        "--cate_file",
        type=str,
        default=CATE_FILE,
        help="类目 JSONL 文件路径",
    )
    parser.add_argument(
        "--common_pool",
        type=str,
        default=COMMON_POOL_FILE,
        help="通用维度候选池 JSON 文件路径",
    )
    parser.add_argument(
        "--specific_pool",
        type=str,
        default=SPECIFIC_POOL_FILE,
        help="类目专属维度候选池 JSON 文件路径（dict，key=first_cate）",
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
        default="gemini-3.1-pro-preview",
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
        cate_file=args.cate_file,
        common_pool_file=args.common_pool,
        specific_pool_file=args.specific_pool,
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
