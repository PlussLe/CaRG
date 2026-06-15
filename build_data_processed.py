"""
build_data_processed.py
~~~~~~~~~~~~~~~~~~~~~~~
针对 sampled_query_ids.json 中的每条 query，调用大模型分析其最相关的维度池，
输出结构化的「维度关注点分析」结果。

维度候选池：
  - 通用维度：data/common_cluster_main_round_2.json  (list of {standard_name, standard_definition})
  - 类目专属：data/specific_cluster_main_round_2.json (dict[cate, list of {standard_name, standard_definition}])

输出：
  data/concern_analysis_output.json

用法:
    python build_data_processed.py
    python build_data_processed.py --workers 8 --max_samples 100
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

INPUT_FILE = os.path.join(DATA_DIR, "sampled_query_ids.json")
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "concern_analysis_output.json")

COMMON_POOL_FILE = os.path.join(DATA_DIR, "common_cluster_main_round_2.json")
SPECIFIC_POOL_FILE = os.path.join(DATA_DIR, "specific_cluster_main_round_2.json")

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

SYSTEM_PROMPT = """你是一位资深的本地生活（--）消费者行为学分析师与业务专家。你的核心任务是深度剖析用户的搜索词（Query），从全局维度字典中挑选最匹配的维度，并挖掘用户在该维度下最真实的线下消费痛点与信息诉求。"""

USER_TEMPLATE = """\
# Role
你是一位资深的本地生活（--）消费者行为学分析师与业务专家。面对海量且长尾的用户 Query，你需要洞察用户背后的真实消费心理、线下交易潜规则以及特定品类的“暗知识”。
你的分析将作为“黄金辅助信息”，帮助下游团队精准把握该 Query 的核心评估重心。

# Task
1. **深度意图解构**：拆解 Query 的显式需求、隐式需求与消费场景。
2. **精准挑选维度**：
   - 从【通用维度候选池】中，严格挑选出最符合该 Query 意图的 **10个** 维度。
   - 从【类目专属维度候选池】中，严格挑选出最符合该 Query 意图的 **5个** 维度（若不足5个则全量挑选）。
3. **撰写关注点剖析（核心！）**：针对挑选出的每一个维度，结合当前 Query 的具体语境，深度剖析用户在这个维度上的心理诉求、线下避坑指南以及对特定品类的期望。

# ⚠️ 分析与剖析准则 (Methodological Guidelines)

【准则一：绝对忠于候选池】
- 挑选的 `dimension_name` 必须与候选池中提供的名称**一字不差**！严禁自行编造。

【准则二：聚焦“信息价值”，剥离“产品交互”与“上帝视角”】
- 你的剖析必须聚焦于用户渴望获取的**【客观内容与信息】**，而非用户渴望使用的【App 功能】或无法预知的【实时物理状态】。
- ❌ 错误示范（交互/实时诉求）：用户怕排队，需要一键排号功能；用户想看地图卡片；用户想知道现在店里有没有空位。
- ✅ 正确示范（信息/决策诉求）：用户怕排队，极其关注该门店常规的高峰期时段提示或排队常态预警；用户关注具体的文字寻址指引（如商场几楼、靠近哪个地铁口）；用户关注该店是否具备真实的官方品牌授权以防山寨。

【准则三：深度挖掘 O2O 线下“暗知识”】
- 鼓励调动你的本地生活业务常识，写出极具针对性的痛点。例如：
  - **实体防伪与底层纠错**：当 Query 包含易错字、同音词、别名或缩写时，用户极其渴望系统能准确识别其真实意图并进行智能纠错，极度害怕被字面生硬匹配误导至山寨店或无关商户。
  - **地域属性与正宗性心智**：当搜索特定地域的特色品类或老字号时，用户核心关注的是其传统风味、核心技艺或原始体验是否得到保留，极度排斥被异地严重改良或工业化流水线生产的“伪特产”。
  - **品类专属交易潜规则**：针对特定垂直品类（如某些按斤称重的餐饮、丽人美发、休闲娱乐等），用户往往对“隐形消费”、“缺斤少两”或“过度推销”有极强的防备心理，极其关注计价透明度与履约真实性。

# Output Format (严格输出 JSON，不要输出任何 Markdown 标记或多余文字)
{{
  "intent_analysis": {{
    "explicit_intent": "字面明确表达的需求",
    "implicit_intent": "推演出的深层需求",
    "consumption_scenario": "推测的消费场景"
  }},
  "concern_analysis": {{
    "common_dimensions": [
      {{
        "dimension_name": "【通用】 - 必须是候选池中的原名",
        "concern_reason": "【紧扣Query】在这个具体语境下，用户为什么极度关注这个维度？他怕踩什么线下坑？期待获取什么关键决策信息？"
      }}
    ],
    "specific_dimensions": [
      {{
        "dimension_name": "【{category}】 - 必须是候选池中的原名",
        "concern_reason": "【紧扣Query】在这个具体语境下，用户为什么极度关注这个维度？他怕踩什么线下坑？期待获取什么关键决策信息？"
      }}
    ]
  }}
}}

# Input
用户Query：【{query}】
所属类目：【{category}】
【通用维度候选池】：\n{common_pool_json}
【类目专属维度候选池】：\n{specific_pool_json}"""


# ==================== 维度池加载 ====================

def load_dimension_pools(
    common_pool_file: str = COMMON_POOL_FILE,
    specific_pool_file: str = SPECIFIC_POOL_FILE,
) -> tuple[list[dict], dict[str, list[dict]]]:
    """
    加载通用维度池和类目专属维度池。

    Returns:
        common_pool: list of {standard_name, standard_definition}
        specific_pool: dict[cate_name, list of {standard_name, standard_definition}]
    """
    with open(common_pool_file, "r", encoding="utf-8") as f:
        common_pool: list[dict] = json.load(f)

    with open(specific_pool_file, "r", encoding="utf-8") as f:
        specific_pool: dict[str, list[dict]] = json.load(f)

    _logger.info(f"通用维度池加载完成，共 {len(common_pool)} 个维度")
    _logger.info(f"类目专属维度池加载完成，共 {len(specific_pool)} 个类目")
    return common_pool, specific_pool


def format_pool_for_prompt(pool: list[dict]) -> str:
    """
    将维度池格式化为 JSON 字符串，仅保留 standard_name 和 standard_definition，
    以紧凑但可读的形式呈现给 LLM。
    """
    simplified = [
        {
            "name": item.get("standard_name", ""),
            "definition": item.get("standard_definition", ""),
        }
        for item in pool
    ]
    return json.dumps(simplified, ensure_ascii=False, indent=2)


# ==================== LLM 调用封装 ====================

class ConcernAnalyzer:
    """调用大模型分析 query 的维度关注点"""

    def __init__(
        self,
        base_url: str = "",
        model: str = "gemeni3.1_pro_proview",
        temperature: float = 0.6,
        max_tokens: int = 8192,
        retries: int = 20,
    ):
        self.base_url = base_url
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.retries = retries

    def analyze(
        self,
        query: str,
        category: str,
        common_pool: list[dict],
        specific_pool_for_cate: list[dict],
    ) -> dict | None:
        """
        对单条 query 进行维度关注点分析。

        Args:
            query: 用户搜索词
            category: 一级类目（如"美食"、"酒店"等）
            common_pool: 通用维度池
            specific_pool_for_cate: 当前类目对应的专属维度池

        Returns:
            解析后的 dict，或 None（失败）
        """
        common_pool_json = format_pool_for_prompt(common_pool)
        specific_pool_json = format_pool_for_prompt(specific_pool_for_cate)

        user_content = USER_TEMPLATE.format(
            query=query,
            category=category,
            common_pool_json=common_pool_json,
            specific_pool_json=specific_pool_json,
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
                    f"[第{attempt}次] JSON解析失败，query='{query[:30]}', 原始内容: {raw[:200]}"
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
        # 去除可能的 markdown 代码块标记
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
        text = text.strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            # 尝试提取最外层 {...} 部分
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
    analyzer: ConcernAnalyzer,
    common_pool: list[dict],
    specific_pool: dict[str, list[dict]],
) -> dict:
    """
    处理单条记录。

    Args:
        item: (query_id, info_dict)，info_dict 含 keyword / first_cate / second_cate / third_cate
        analyzer: ConcernAnalyzer 实例
        common_pool: 通用维度池
        specific_pool: 类目专属维度池（全量）

    Returns:
        处理结果 dict
    """
    query_id, info = item
    keyword = info.get("keyword", "")
    first_cate = info.get("first_cate", "")

    # 获取当前类目的专属维度池，若不存在则使用空列表
    specific_pool_for_cate: list[dict] = specific_pool.get(first_cate, [])

    result = analyzer.analyze(
        query=keyword,
        category=first_cate,
        common_pool=common_pool,
        specific_pool_for_cate=specific_pool_for_cate,
    )

    return {
        "query_id": query_id,
        "keyword": keyword,
        "first_cate": first_cate,
        "second_cate": info.get("second_cate", ""),
        "third_cate": info.get("third_cate", ""),
        "success": result is not None,
        "concern_analysis": result,
    }


# ==================== 主流程 ====================

def run(
    input_file: str = INPUT_FILE,
    output_file: str = OUTPUT_FILE,
    common_pool_file: str = COMMON_POOL_FILE,
    specific_pool_file: str = SPECIFIC_POOL_FILE,
    base_url: str = "",
    model: str = "gemeni-3.1-pro-preview",
    temperature: float = 0.6,
    max_tokens: int = 8192,
    workers: int = 8,
    retries: int = 3,
    max_samples: int = 0,
):
    # 加载维度池
    common_pool, specific_pool = load_dimension_pools(common_pool_file, specific_pool_file)

    # 加载输入数据
    _logger.info(f"加载输入数据: {input_file}")
    with open(input_file, "r", encoding="utf-8") as f:
        data: dict = json.load(f)

    items = list(data.items())
    if max_samples > 0:
        items = items[:max_samples]
    _logger.info(f"共 {len(items)} 条待处理")

    # 加载已有结果（支持断点续传）
    # 已保存文件为压平格式（无 success 字段），凡存在于文件中的条目均视为成功
    existing_results: dict[str, dict] = {}
    if os.path.exists(output_file):
        try:
            with open(output_file, "r", encoding="utf-8") as f:
                existing_list = json.load(f)
            for rec in existing_list:
                qid = rec.get("query_id")
                if qid:
                    # 将压平格式还原为内部处理格式，便于后续合并排序
                    existing_results[qid] = {
                        "query_id": qid,
                        "keyword": rec.get("query", ""),
                        "first_cate": rec.get("first_cate", ""),
                        "success": True,
                        "concern_analysis": {
                            "concern_analysis": {
                                "common_dimensions": [
                                    {"dimension_name": d["dimension_name"], "concern_reason": d["concern_reason"]}
                                    for d in rec.get("common_dimensions", [])
                                ],
                                "specific_dimensions": [
                                    {"dimension_name": d["dimension_name"], "concern_reason": d["concern_reason"]}
                                    for d in rec.get("specific_dimensions", [])
                                ],
                            }
                        },
                    }
            _logger.info(f"断点续传：已找到 {len(existing_results)} 条成功记录，跳过重复处理")
        except Exception as e:
            _logger.warning(f"读取已有结果失败，将从头开始: {e}")

    # 过滤掉已处理成功的条目
    items_to_process = [
        (qid, info) for qid, info in items if qid not in existing_results
    ]
    _logger.info(f"实际需要处理: {len(items_to_process)} 条")

    analyzer = ConcernAnalyzer(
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
                process_single, item, analyzer, common_pool, specific_pool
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
                    "query_id": item[0],
                    "keyword": item[1].get("keyword", ""),
                    "first_cate": item[1].get("first_cate", ""),
                    "second_cate": item[1].get("second_cate", ""),
                    "third_cate": item[1].get("third_cate", ""),
                    "success": False,
                    "concern_analysis": None,
                    "error": str(e),
                })

            if i % 50 == 0 or i == len(items_to_process):
                elapsed = time.time() - t_start
                success_count = sum(1 for r in new_results if r.get("success"))
                _logger.info(
                    f"进度: {i}/{len(items_to_process)} | 成功: {success_count} | 耗时: {elapsed:.1f}s"
                )

                # 每 50 条做一次中间保存（断点续传支持）
                _save_results(
                    output_file,
                    list(existing_results.values()) + new_results,
                    items,
                )

    # 最终保存：按原始输入顺序排列
    all_results = list(existing_results.values()) + new_results
    _save_results(output_file, all_results, items)

    total_elapsed = time.time() - t_start
    success_count = sum(1 for r in all_results if r.get("success"))
    _logger.info(
        f"✅ 完成！总计: {len(all_results)} | 成功: {success_count} | "
        f"失败: {len(all_results) - success_count} | 耗时: {total_elapsed:.1f}s"
    )
    _logger.info(f"结果已保存至: {output_file}")


def _flatten_record(record: dict) -> dict:
    """
    将单条处理结果压平为最终保存格式：
    {
        "query_id": ...,
        "query": ...,
        "first_cate": ...,
        "common_dimensions": [
            {"dimension_name": "...", "concern_reason": "..."},
            ...
        ],
        "specific_dimensions": [
            {"dimension_name": "...", "concern_reason": "..."},
            ...
        ]
    }
    """
    concern = record.get("concern_analysis") or {}
    concern_analysis = concern.get("concern_analysis", concern)  # 兼容直接包含 common_dimensions 的情况

    common_dims = []
    for dim in concern_analysis.get("common_dimensions", []):
        common_dims.append({
            "dimension_name": dim.get("dimension_name", ""),
            "concern_reason": dim.get("concern_reason", ""),
        })

    specific_dims = []
    for dim in concern_analysis.get("specific_dimensions", []):
        specific_dims.append({
            "dimension_name": dim.get("dimension_name", ""),
            "concern_reason": dim.get("concern_reason", ""),
        })

    return {
        "query_id": record.get("query_id", ""),
        "query": record.get("keyword", ""),
        "first_cate": record.get("first_cate", ""),
        "common_dimensions": common_dims,
        "specific_dimensions": specific_dims,
    }


def _save_results(output_file: str, results: list[dict], original_items: list[tuple]) -> None:
    """
    按原始输入顺序对结果排序后，压平为简洁格式保存到文件。
    每条记录格式：
    {
        "query_id": ...,
        "query": ...,
        "first_cate": ...,
        "common_dimensions": [{"dimension_name": ..., "concern_reason": ...}, ...],
        "specific_dimensions": [{"dimension_name": ..., "concern_reason": ...}, ...]
    }
    """
    # 按原始顺序排序
    order_map = {qid: idx for idx, (qid, _) in enumerate(original_items)}
    sorted_results = sorted(
        results,
        key=lambda r: order_map.get(r.get("query_id", ""), float("inf")),
    )
    # 只保存成功的条目，并压平格式
    flattened = [
        _flatten_record(r)
        for r in sorted_results
        if r.get("success")
    ]
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(flattened, f, ensure_ascii=False, indent=2)


# ==================== 主入口 ====================

def main():
    parser = argparse.ArgumentParser(description="Query 维度关注点分析器")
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
        "--common_pool",
        type=str,
        default=COMMON_POOL_FILE,
        help="通用维度池文件路径",
    )
    parser.add_argument(
        "--specific_pool",
        type=str,
        default=SPECIFIC_POOL_FILE,
        help="类目专属维度池文件路径",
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
    parser.add_argument("--temperature", type=float, default=0.6, help="温度参数")
    parser.add_argument("--max_tokens", type=int, default=8192, help="最大 token 数")
    parser.add_argument("--workers", type=int, default=8, help="并发线程数")
    parser.add_argument("--retries", type=int, default=20, help="失败重试次数")
    parser.add_argument(
        "--max_samples",
        type=int,
        default=200,
        help="最多处理多少条（0 表示全部）",
    )

    args = parser.parse_args()

    # 如果命令行传入了单个 key，则覆盖 API_KEYS 列表
    if args.api_key:
        global API_KEYS
        API_KEYS = [args.api_key]

    run(
        input_file=args.input,
        output_file=args.output,
        common_pool_file=args.common_pool,
        specific_pool_file=args.specific_pool,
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
