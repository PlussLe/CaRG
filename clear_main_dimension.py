"""
clear_main_dimension.py
~~~~~~~~~~~~~~~~~~~~~~~
对 common_cluster_processed.json 和 specific_cluster_processed.json 进行
两轮 LLM 合并去重，最终输出绝对干净、互斥的核心维度字典。

流程：
  第一轮：每 100 条一批，并行调用 LLM → 各批次返回中间维度列表
  第二轮：把所有批次结果汇总，再整体调用一次 LLM 做全局终极合并

输入：
  data/common_cluster_processed.json   -- list[str]
  data/specific_cluster_processed.json -- dict[cate, list[str]]

输出：
  data/common_cluster_main.json
      [{"standard_name": "...", "standard_definition": "..."}, ...]

  data/specific_cluster_main.json
      {
          "美食": [{"standard_name": "...", "standard_definition": "..."}, ...],
          ...
      }

使用方式：
  python clear_main_dimension.py
  python clear_main_dimension.py --batch_size 100 --workers 8
  python clear_main_dimension.py --common_only
  python clear_main_dimension.py --specific_only --cate_filter 美食,酒店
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


# ==================== 配置 ====================

DEFAULT_DATA_DIR = (
    ""
)
DEFAULT_BATCH_SIZE = 100
DEFAULT_WORKERS = 3
DEFAULT_RETRIES = 20
BASE_URL = ""
MODEL = "gemini-3.1-pro-preview"

COMMON_PROCESSED = "common_cluster_processed.json"
SPECIFIC_PROCESSED = "specific_cluster_processed.json"
COMMON_ROUND1_OUTPUT = "common_cluster_main_round_1.json"
COMMON_ROUND2_OUTPUT = "common_cluster_main_round_2.json"
SPECIFIC_ROUND1_OUTPUT = "specific_cluster_main_round_1.json"
SPECIFIC_ROUND2_OUTPUT = "specific_cluster_main_round_2.json"

# ==================== Prompt ====================

SYSTEM_PROMPT = (
    "你是一位顶尖的--底层数据架构师与分类学专家（Taxonomy Expert）。"
    "你擅长站在全局视角，对存在冗余的标签体系进行解耦、去重与重组，"
    "最终构建出符合 MECE 原则（相互独立、完全穷尽）的黄金数据字典（Golden Schema）。"
)

USER_PROMPT_TEMPLATE = """\
# Background

我为你提供了一组【代表性评估维度】。这些维度是前期从各个数据簇中提炼出来的"簇代表"。

但在全局视角下，这批代表维度之间依然存在严重的"语义重叠"、"上下位包含"以及"概念缝合（一个维度里混杂了两个不相关的物理概念）"等问题。

# Task

请你对输入的这批维度进行**全局去重、解耦与终极合并**，输出一套绝对干净、互斥、原子化的核心维度字典。

# ⚠️ 全局合并与重组准则 (Guidelines)

1. **强力去重与合并（Deduplicate & Merge）**：
   - 只要核心评估主旨相同（如"营业状态准确性"与"门店信息准确度"），必须强行合并。
   - 包含关系处理：如果 A 是 B 的子集（如"排队时间"是"履约效率"的子集），请将 A 融入 B 的定义中，保留上位维度 B。

2. **解耦拆分缝合怪（Decouple & Split）—— 🔴 极其重要！**：
   - 如果发现某个输入维度是"缝合怪"（例如："门店营业状态与距离便利度"同时包含了"营业状态"和"距离"两个完全独立的变量），请**务必将其无情拆开**！
   - 绝对不允许最终输出的维度中存在这种逻辑缝合，否则会导致后续打分系统崩溃！

3. **严防过度合并（Prevent Over-merging）**：
   - 保持维度的"原子性"。不要为了减少数量，把两个独立的重要维度强行捏在一起（例如：绝对不能把"价格性价比"和"服务态度"合并成"综合体验"）。

4. **撰写终极定义（Final Standardize）**：
   - 命名规范：必须严格保留前缀【{prefix}】，格式为「【{prefix}】 - 维度名称」。名称要求精炼、专业。
   - 定义规范：必须是高度抽象、客观的词典式解释。请使用"评估商户是否……"、"衡量……的程度"等句式。严禁包含具体品牌名、地名或主观情绪词。

# Output Format（严格输出 JSON，不要输出任何其他内容）

{{
  "global_analysis": "简述你发现了哪些重叠概念？你对哪些缝合概念进行了解耦拆分？（约100字）",
  "final_dimensions": [
    {{
      "standard_name": "【{prefix}】 - 终极标准维度名称",
      "standard_definition": "高度包容且互斥的客观词典式定义。",
      "merged_source_ids": [1, 5, 8]
    }}
  ],
  "discarded_ids": []
}}

⚠️ 要求：所有输入的 ID 必须且只能出现在 merged_source_ids 或 discarded_ids 中，绝不能遗漏！

# Input

当前处理的类目前缀：【{prefix}】

待去重解耦的代表维度列表：

{candidates_json_with_ids}
"""


# ==================== 工具函数 ====================

def parse_dimension_text(text: str) -> tuple[str, str]:
    """将 '名称: 定义' 格式字符串拆分为 (name, definition)。"""
    sep_match = re.search(r"[：:]", text)
    if sep_match:
        idx = sep_match.start()
        return text[:idx].strip(), text[idx + 1:].strip()
    return text.strip(), ""


def build_candidates_json(items: list[dict]) -> str:
    """将 [{id, original_name, original_definition}] 列表序列化为 JSON 字符串。"""
    return json.dumps(items, ensure_ascii=False, indent=2)


def safe_extract_json(text: str) -> dict | None:
    """从模型输出中安全提取 JSON 对象（兼容 markdown 代码块、thinking 标签、截断输出）。"""
    text = text.strip()
    # 去除 markdown 代码块标记
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    # 去除 thinking 推理块
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

    # 尝试直接解析
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # 提取最外层 {...}
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass

    # 模型输出被截断时，尝试只提取 final_dimensions 已完整的部分
    # 找到 final_dimensions 数组起始位置，截取已完整的元素
    fd_match = re.search(r'"final_dimensions"\s*:\s*\[', text, re.DOTALL)
    if fd_match:
        array_start = fd_match.end()  # '[' 后面的位置
        # 逐步截取完整的 JSON 对象，忽略不完整的最后一个
        depth = 1
        i = array_start
        last_complete = array_start  # 记录最后一个完整元素后的位置
        while i < len(text) and depth > 0:
            c = text[i]
            if c == '{':
                depth += 1
            elif c == '}':
                depth -= 1
                if depth == 1:  # 回到数组层，一个完整对象结束
                    last_complete = i + 1
            elif c == ']' and depth == 1:
                break
            i += 1
        if last_complete > array_start:
            # 构造一个尽量合法的 JSON：只保留已完整的维度
            fragment = text[array_start:last_complete].rstrip(",").strip()
            fake_json = '{"final_dimensions": [' + fragment + '], "discarded_ids": [], "global_analysis": "(truncated)"}'
            try:
                result = json.loads(fake_json)
                _logger.warning("safe_extract_json: 检测到截断输出，已提取部分完整维度")
                return result
            except json.JSONDecodeError:
                pass

    return None


def texts_to_candidate_items(texts: list[str], id_offset: int = 1) -> list[dict]:
    """将原始文本列表转换为 [{id, original_name, original_definition}] 格式。"""
    items = []
    for i, text in enumerate(texts):
        name, definition = parse_dimension_text(text)
        items.append({
            "id": id_offset + i,
            "original_name": name,
            "original_definition": definition,
        })
    return items


def dims_to_candidate_items(dims: list[dict], id_offset: int = 1) -> list[dict]:
    """将第一轮输出的维度列表转换为第二轮输入的候选格式。"""
    items = []
    for i, d in enumerate(dims):
        items.append({
            "id": id_offset + i,
            "original_name": d.get("standard_name", ""),
            "original_definition": d.get("standard_definition", ""),
        })
    return items


# ==================== LLM 调用（单批） ====================

def call_llm_one_batch(
    prefix: str,
    candidate_items: list[dict],
    retries: int = DEFAULT_RETRIES,
    label: str = "",
) -> list[dict]:
    """
    对单批候选调用 LLM，返回 final_dimensions 列表。
    每个元素只保留 standard_name / standard_definition 字段。
    失败时返回空列表。
    """
    candidates_json_str = build_candidates_json(candidate_items)
    user_content = USER_PROMPT_TEMPLATE.format(
        prefix=prefix,
        candidates_json_with_ids=candidates_json_str,
    )

    for attempt in range(1, retries + 1):
        try:
            api_key = pick_api_key()
            client = OpenAI(api_key=api_key, base_url=BASE_URL)
            response = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_content},
                ],
                temperature=0.3,
                max_tokens=16384,
            )
            raw = response.choices[0].message.content
            result = safe_extract_json(raw)
            if result and "final_dimensions" in result:
                analysis = result.get("global_analysis", "")
                if analysis:
                    _logger.info(f"    [{label}] 分析: {analysis[:120]}")
                dims = result["final_dimensions"]
                return [
                    {
                        "standard_name": d.get("standard_name", "").strip(),
                        "standard_definition": d.get("standard_definition", "").strip(),
                    }
                    for d in dims
                    if d.get("standard_name", "").strip()
                ]
            _logger.warning(f"  [{label}] 第{attempt}次解析 JSON 失败，原始: {raw[:300]}")
        except Exception as e:
            _logger.warning(f"  [{label}] 第{attempt}/{retries}次调用失败: {e}")
            if attempt < retries:
                time.sleep(5)

    _logger.error(f"  ❌ [{label}] 彻底失败，返回空列表")
    return []


# ==================== 两轮处理主逻辑 ====================

def process_two_rounds(
    prefix: str,
    texts: list[str],
    batch_size: int,
    workers: int,
    retries: int,
    round1_save_path: str = "",
) -> tuple[list[dict], list[dict]]:
    """
    两轮处理：
      第一轮：将 texts 按 batch_size 分批，并行调用 LLM，各批返回中间维度
      第二轮：汇总第一轮所有结果，整体再调用一次 LLM 做全局终极合并

    round1_save_path: 若非空，第一轮汇总结果写入该路径
    返回：(第一轮汇总维度列表, 第二轮最终维度列表)
    """
    n = len(texts)
    batches = [texts[i: i + batch_size] for i in range(0, n, batch_size)]
    n_batches = len(batches)
    _logger.info(f"[{prefix}] 共 {n} 条，第一轮分 {n_batches} 批（每批≤{batch_size}，并行）")

    # ===== 第一轮：并行 =====
    round1_results: list[list[dict]] = [[] for _ in range(n_batches)]

    def _round1_worker(batch_idx: int) -> tuple[int, list[dict]]:
        batch = batches[batch_idx]
        id_offset = batch_idx * batch_size + 1
        candidate_items = texts_to_candidate_items(batch, id_offset)
        label = f"{prefix} 第一轮 批次{batch_idx + 1}/{n_batches}"
        result = call_llm_one_batch(prefix, candidate_items, retries, label)
        return batch_idx, result

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(_round1_worker, i): i for i in range(n_batches)}
        for future in as_completed(futures):
            batch_idx, result = future.result()
            round1_results[batch_idx] = result
            _logger.info(
                f"  [{prefix}] 第一轮 批次{batch_idx + 1}/{n_batches} 完成，"
                f"得到 {len(result)} 条中间维度"
            )

    # 汇总第一轮结果（简单去重，按 standard_name）
    merged_after_r1: list[dict] = []
    seen_names: set[str] = set()
    for batch_result in round1_results:
        for d in batch_result:
            name = d.get("standard_name", "")
            if name and name not in seen_names:
                merged_after_r1.append(d)
                seen_names.add(name)

    _logger.info(
        f"  [{prefix}] 第一轮汇总后共 {len(merged_after_r1)} 条中间维度"
    )

    # 保存第一轮结果
    if round1_save_path:
        with open(round1_save_path, "w", encoding="utf-8") as f:
            json.dump(merged_after_r1, f, ensure_ascii=False, indent=2)
        _logger.info(f"  [{prefix}] 第一轮结果已保存: {round1_save_path}")

    # ===== 第二轮：整体一次调用 =====
    if not merged_after_r1:
        _logger.warning(f"  [{prefix}] 第一轮结果为空，跳过第二轮")
        return merged_after_r1, []

    _logger.info(f"  [{prefix}] 开始第二轮全局合并...")
    candidate_items_r2 = dims_to_candidate_items(merged_after_r1, id_offset=1)
    label_r2 = f"{prefix} 第二轮 全局合并（{len(candidate_items_r2)} 条）"
    _logger.info(f"  [{prefix}] {label_r2}")

    final_dims = call_llm_one_batch(prefix, candidate_items_r2, retries, label_r2)

    _logger.info(
        f"  [{prefix}] ✅ 两轮处理完成：{n} 条原始 → "
        f"{len(merged_after_r1)} 条中间 → {len(final_dims)} 条最终维度"
    )
    return merged_after_r1, final_dims


# ==================== 主流程 ====================

def run(
    data_dir: str = DEFAULT_DATA_DIR,
    batch_size: int = DEFAULT_BATCH_SIZE,
    workers: int = DEFAULT_WORKERS,
    retries: int = DEFAULT_RETRIES,
    common_only: bool = False,
    specific_only: bool = False,
    cate_filter: str = "",
):
    common_processed_path = os.path.join(data_dir, COMMON_PROCESSED)
    specific_processed_path = os.path.join(data_dir, SPECIFIC_PROCESSED)
    common_r1_path = os.path.join(data_dir, COMMON_ROUND1_OUTPUT)
    common_r2_path = os.path.join(data_dir, COMMON_ROUND2_OUTPUT)
    specific_r1_path = os.path.join(data_dir, SPECIFIC_ROUND1_OUTPUT)
    specific_r2_path = os.path.join(data_dir, SPECIFIC_ROUND2_OUTPUT)

    # ========== 处理 common ==========
    if not specific_only:
        _logger.info("=" * 60)
        _logger.info("===== 处理 common_cluster_processed.json =====")
        _logger.info("=" * 60)

        common_texts: list[str] = json.load(open(common_processed_path, encoding="utf-8"))
        _, common_r2 = process_two_rounds(
            prefix="通用",
            texts=common_texts,
            batch_size=batch_size,
            workers=workers,
            retries=retries,
            round1_save_path=common_r1_path,
        )

        with open(common_r2_path, "w", encoding="utf-8") as f:
            json.dump(common_r2, f, ensure_ascii=False, indent=2)
        _logger.info(f"✅ common 第二轮结果已保存: {common_r2_path}  共 {len(common_r2)} 条")

    # ========== 处理 specific ==========
    if not common_only:
        _logger.info("=" * 60)
        _logger.info("===== 处理 specific_cluster_processed.json =====")
        _logger.info("=" * 60)

        specific_texts_map: dict[str, list[str]] = json.load(
            open(specific_processed_path, encoding="utf-8")
        )

        # 支持只处理指定类目
        if cate_filter:
            target_cates = [c.strip() for c in cate_filter.split(",") if c.strip()]
            specific_texts_map = {
                k: v for k, v in specific_texts_map.items() if k in target_cates
            }
            _logger.info(f"  类目过滤，仅处理: {list(specific_texts_map.keys())}")

        # 断点续跑：分别读取第一轮和第二轮已有结果
        if os.path.exists(specific_r1_path):
            with open(specific_r1_path, encoding="utf-8") as f:
                specific_r1: dict[str, list[dict]] = json.load(f)
        else:
            specific_r1 = {}

        if os.path.exists(specific_r2_path):
            with open(specific_r2_path, encoding="utf-8") as f:
                specific_r2: dict[str, list[dict]] = json.load(f)
            _logger.info(f"  发现已有第二轮结果，已完成类目: {list(specific_r2.keys())}")
        else:
            specific_r2 = {}

        for cate, texts in specific_texts_map.items():
            if cate in specific_r2:
                _logger.info(f"  [{cate}] 第二轮已存在，跳过")
                continue

            _logger.info(f"\n----- 开始处理类目: 【{cate}】（{len(texts)} 条候选） -----")
            r1_result, r2_result = process_two_rounds(
                prefix=cate,
                texts=texts,
                batch_size=batch_size,
                workers=workers,
                retries=retries,
            )

            # 保存第一轮（追加当前类目）
            specific_r1[cate] = r1_result
            with open(specific_r1_path, "w", encoding="utf-8") as f:
                json.dump(specific_r1, f, ensure_ascii=False, indent=2)

            # 保存第二轮（追加当前类目，断点续跑保障）
            specific_r2[cate] = r2_result
            with open(specific_r2_path, "w", encoding="utf-8") as f:
                json.dump(specific_r2, f, ensure_ascii=False, indent=2)

            _logger.info(
                f"  [{cate}] 已保存：第一轮 {len(r1_result)} 条，第二轮 {len(r2_result)} 条"
            )

        _logger.info(f"\n✅ specific 第一轮已保存: {specific_r1_path}")
        _logger.info(f"✅ specific 第二轮已保存: {specific_r2_path}")
        total_r2 = sum(len(v) for v in specific_r2.values())
        _logger.info(f"   类目数={len(specific_r2)}  第二轮总维度数={total_r2}")

    # ========== 最终统计 ==========
    _logger.info("\n" + "=" * 60)
    _logger.info("===== 最终统计 =====")
    if not specific_only:
        if os.path.exists(common_r1_path):
            r1: list = json.load(open(common_r1_path, encoding="utf-8"))
            _logger.info(f"  common 第一轮: {len(r1)} 条  → {common_r1_path}")
        if os.path.exists(common_r2_path):
            r2: list = json.load(open(common_r2_path, encoding="utf-8"))
            _logger.info(f"  common 第二轮: {len(r2)} 条  → {common_r2_path}")
    if not common_only:
        if os.path.exists(specific_r2_path):
            sf: dict = json.load(open(specific_r2_path, encoding="utf-8"))
            for cate, dims in sf.items():
                _logger.info(f"  specific/{cate} 第二轮: {len(dims)} 条")


# ==================== 主入口 ====================

def main():
    parser = argparse.ArgumentParser(
        description="维度两轮合并去重工具（第一轮并行分批 + 第二轮全局终极合并）"
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default=DEFAULT_DATA_DIR,
        help="数据目录",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"第一轮每批维度数量（默认 {DEFAULT_BATCH_SIZE}）",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help=f"第一轮并发线程数（默认 {DEFAULT_WORKERS}）",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=DEFAULT_RETRIES,
        help=f"每批失败重试次数（默认 {DEFAULT_RETRIES}）",
    )
    parser.add_argument(
        "--common_only",
        action="store_true",
        help="只处理 common 维度",
    )
    parser.add_argument(
        "--specific_only",
        action="store_true",
        help="只处理 specific 维度",
    )
    parser.add_argument(
        "--cate_filter",
        type=str,
        default="",
        help="只处理指定类目（逗号分隔，如：美食,酒店），为空则处理全部",
    )
    args = parser.parse_args()
    run(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        workers=args.workers,
        retries=args.retries,
        common_only=args.common_only,
        specific_only=args.specific_only,
        cate_filter=args.cate_filter,
    )


if __name__ == "__main__":
    main()
